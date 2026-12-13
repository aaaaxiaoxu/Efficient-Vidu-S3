//! In-process GB10 GPU runtime. Torch implements model operators, not queue ownership.
use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::{atomic::{AtomicU64, Ordering}, mpsc, Mutex};
use std::thread;

type Handle = usize;
type Status = c_int;
type Chunk = extern "C" fn(usize) -> Status;
type Gemm = extern "C" fn(usize, usize, usize, usize, usize, i32, i32, i32, i32, i32, Handle) -> Status;
const DEPTH: usize = 2;
const STREAMS: usize = if cfg!(gb10) { 3 } else { 2 };

#[link(name = "cuda")]
extern "C" {
    fn cuCtxGetCurrent(context: *mut Handle) -> Status;
    fn cuCtxPushCurrent_v2(context: Handle) -> Status;
    fn cuCtxPopCurrent_v2(context: *mut Handle) -> Status;
    fn cuStreamCreate(stream: *mut Handle, flags: u32) -> Status;
    fn cuStreamDestroy_v2(stream: Handle) -> Status;
    fn cuStreamSynchronize(stream: Handle) -> Status;
    fn cuStreamWaitEvent(stream: Handle, event: Handle, flags: u32) -> Status;
    fn cuEventCreate(event: *mut Handle, flags: u32) -> Status;
    fn cuEventDestroy_v2(event: Handle) -> Status;
    fn cuEventRecord(event: Handle, stream: Handle) -> Status;
    #[cfg(gb10)]
    fn cuEventSynchronize(event: Handle) -> Status;
    fn cuEventElapsedTime(ms: *mut f32, start: Handle, end: Handle) -> Status;
    fn cuGraphLaunch(graph: Handle, stream: Handle) -> Status;
    fn cuMemAlloc_v2(address: *mut u64, bytes: usize) -> Status;
    fn cuMemFree_v2(address: u64) -> Status;
}

#[derive(Default)]
struct Arena {
    slots: HashMap<u64, (usize, u64)>,
    hits: u64,
    allocs: u64,
}

#[derive(Default)]
pub struct Engine {
    context: Handle,
    streams: [Handle; STREAMS],
    timeline: [[Handle; 2]; DEPTH],
    #[cfg(gb10)]
    sr_ready: [Handle; DEPTH],
    arena: Mutex<Arena>,
    g64: AtomicU64,
    g128: AtomicU64,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            for s in self.streams.into_iter().filter(|s| *s != 0) {
                cuStreamSynchronize(s);
            }
            for &(_, p) in self.arena.get_mut().unwrap().slots.values() {
                cuMemFree_v2(p);
            }
            for e in self.timeline.into_iter().flatten().filter(|e| *e != 0) {
                cuEventDestroy_v2(e);
            }
            #[cfg(gb10)]
            for e in self.sr_ready.into_iter().filter(|e| *e != 0) {
                cuEventDestroy_v2(e);
            }
            for s in self.streams.into_iter().filter(|s| *s != 0) {
                cuStreamDestroy_v2(s);
            }
        }
    }
}

fn check(code: Status) -> Result<(), Status> {
    if code == 0 { Ok(()) } else { Err(code) }
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_open(result: *mut *mut Engine) -> Status {
    let mut r = Box::<Engine>::default();
    let open = (|| {
        check(cuCtxGetCurrent(&mut r.context))?;
        if r.context == 0 { return Err(201); }
        for s in &mut r.streams { check(cuStreamCreate(s, 1))?; }
        for t in &mut r.timeline {
            for event in t { check(cuEventCreate(event, 0))?; }
        }
        #[cfg(gb10)]
        for event in &mut r.sr_ready {
            check(cuEventCreate(event, 2))?; // Dependency only, no timing.
        }
        Ok(())
    })();
    match open {
        Ok(()) => { *result = Box::into_raw(r); 0 }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_close(r: *mut Engine) { drop(Box::from_raw(r)); }

#[no_mangle]
pub extern "C" fn gb10_engine_stream(r: &Engine, lane: usize) -> Handle { r.streams[lane] }

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_graph_launch(r: &Engine, graph: Handle) -> Status {
    cuGraphLaunch(graph, r.streams[0])
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_kv(r: &Engine, slot: u64, size: usize, result: *mut u64) -> Status {
    let mut arena = r.arena.lock().unwrap();
    if let Some((cap, p)) = arena.slots.get(&slot).copied() {
        if cap >= size {
            *result = p;
            arena.hits += 1;
            return 0;
        }
    }
    let mut p = 0;
    let size = size.next_multiple_of(4 * 1024 * 1024);
    let status = cuMemAlloc_v2(&mut p, size);
    if status != 0 { return status; }
    if let Some((_, old)) = arena.slots.insert(slot, (size, p)) {
        // Scratch K/V never leaves the compute stream and the new packing replaces it.
        let status = cuStreamSynchronize(r.streams[0]);
        if status != 0 { return status; }
        let status = cuMemFree_v2(old);
        if status != 0 { return status; }
    }
    *result = p;
    arena.allocs += 1;
    0
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_gemm(
    r: &Engine, launch: Gemm, a: usize, sa: usize, b: usize, sb: usize, out: usize,
    m: i32, n: i32, k: i32, group: i32, variant: i32,
) -> Status {
    let code = launch(a, sa, b, sb, out, m, n, k, group, variant, r.streams[0]);
    if code == 0 {
        (if group == 64 { &r.g64 } else { &r.g128 }).fetch_add(1, Ordering::Relaxed);
    }
    code
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_stats(r: &Engine, out: *mut [u64; 5]) {
    let a = r.arena.lock().unwrap();
    *out = [a.allocs, a.hits, a.slots.values().map(|s| s.0 as u64).sum(),
            r.g64.load(Ordering::Relaxed), r.g128.load(Ordering::Relaxed)];
}

fn run(r: &Engine, count: usize, calculate: Chunk, decode: impl Fn(usize) -> Status + Sync) -> Result<f32, Status> {
    thread::scope(|scope| {
        let decode = &decode;
        let (sender, work) = mpsc::sync_channel::<usize>(DEPTH);
        let (done, results) = mpsc::channel::<(usize, Status)>();
        scope.spawn(move || unsafe {
            let attach = cuCtxPushCurrent_v2(r.context);
            for seq in work {
                let slot = seq % DEPTH;
                let code = if attach == 0 {
                    let wait = cuStreamWaitEvent(r.streams[1], r.timeline[slot][1], 0);
                    if wait == 0 { decode(seq) } else { wait }
                } else { attach };
                if done.send((seq, code)).is_err() || code != 0 { break; }
            }
            if attach == 0 { cuCtxPopCurrent_v2(&mut 0); }
        });
        let mut elapsed = 0.0;
        let mut retire = |seq: usize| -> Result<(), Status> {
            let (reported, code) = results.recv().map_err(|_| -2)?;
            check(code)?;
            if reported != seq { return Err(-3); }
            let [start, end] = r.timeline[seq % DEPTH];
            let mut ms = 0.0;
            unsafe {
                // The frame decoder can enqueue work without draining its stream.
                #[cfg(gb10)]
                check(cuEventSynchronize(end))?;
                check(cuEventElapsedTime(&mut ms, start, end))?;
            }
            elapsed += ms;
            Ok(())
        };
        unsafe {
            for seq in 0..count {
                if seq >= DEPTH { retire(seq - DEPTH)?; }
                let [start, end] = r.timeline[seq % DEPTH];
                check(cuEventRecord(start, r.streams[0]))?;
                check(calculate(seq))?;
                check(cuEventRecord(end, r.streams[0]))?;
                sender.send(seq).map_err(|_| -2)?;
            }
            drop(sender);
            for seq in count.saturating_sub(DEPTH)..count { retire(seq)?; }
        }
        Ok(elapsed)
    })
}

#[no_mangle]
pub unsafe extern "C" fn gb10_engine_run(
    r: &Engine, count: usize, calculate: Chunk, decode: Chunk, ms: *mut f32,
) -> Status {
    let work = run(r, count, calculate, |seq| decode(seq));
    let tails = r.streams.map(|s| cuStreamSynchronize(s));
    match work {
        Ok(time) => { *ms = time; tails.into_iter().find(|s| *s != 0).unwrap_or(0) }
        Err(code) => code,
    }
}

// One chunk produces three latents, each decoding to four RGB frames.
// The portrait head (frame zero) is submitted before entering this queue.
#[cfg(gb10)]
#[no_mangle]
pub unsafe extern "C" fn gb10_engine_run_frames(
    r: &Engine, count: usize, calculate: Chunk, decode: Chunk,
    submit: extern "C" fn(usize, usize) -> Status,
    ceiling: usize, lead_s: f64, adaptive: c_int, ms: *mut f32,
) -> Status {
    if !matches!(ceiling, 2 | 4 | 6) || !lead_s.is_finite() { return -8; }
    let epoch = std::time::Instant::now();
    let work = thread::scope(|scope| {
        // Rendezvous: queue the consumer's wait before reusing either event slot.
        let (send, receive) = mpsc::sync_channel::<usize>(0);
        let consumer = scope.spawn(move || -> Result<(), Status> {
            check(cuCtxPushCurrent_v2(r.context))?;
            let result = (|| {
                for group in receive {
                    check(cuStreamWaitEvent(r.streams[2], r.sr_ready[group % DEPTH], 0))?;
                    for frame in group * 4 + 1..=group * 4 + 4 {
                        let slack = lead_s + frame as f64 / 24.0 - epoch.elapsed().as_secs_f64();
                        let credits = if adaptive == 0 { ceiling }
                            else if slack > 0.44 { 2 } else if slack > 0.30 { 4 } else { 6 };
                        check(submit(frame, ceiling.min(credits)))?;
                    }
                }
                Ok(())
            })();
            cuCtxPopCurrent_v2(&mut 0);
            result
        });
        let produced = run(r, count, calculate, |seq| {
            for group in seq * 3..seq * 3 + 3 {
                let code = decode(group);
                if code != 0 { return code; }
                let code = cuEventRecord(r.sr_ready[group % DEPTH], r.streams[1]);
                if code != 0 { return code; }
                if send.send(group).is_err() { return -6; }
            }
            0
        });
        drop(send);
        consumer.join().map_err(|_| -7)??;
        produced
    });
    let tails = r.streams.map(|s| cuStreamSynchronize(s));
    match work {
        Ok(time) => { *ms = time; tails.into_iter().find(|s| *s != 0).unwrap_or(0) }
        Err(code) => code,
    }
}

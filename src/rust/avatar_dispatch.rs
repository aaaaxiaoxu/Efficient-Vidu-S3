//! Thin, single-device controller. Device tensors never cross this protocol.

use std::error::Error;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

fn exchange(input: &mut impl Write, output: &mut impl BufRead, command: &str) -> io::Result<String> {
    writeln!(input, "{command}")?;
    input.flush()?;
    let mut response = String::new();
    if output.read_line(&mut response)? == 0 || !response.starts_with("ok ") {
        return Err(io::Error::other(format!("{command}: {}", response.trim())));
    }
    Ok(response.trim().into())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 3 || args[1] != "--" {
        return Err("usage: avatar_dispatch PLAN -- WORKER [ARGS...]".into());
    }
    let plan = fs::read_to_string(&args[0])?;
    let started = Instant::now();
    let mut child = Command::new(&args[2])
        .args(&args[3..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let result = (|| -> Result<(), Box<dyn Error>> {
        let mut input = child.stdin.take().ok_or("missing worker stdin")?;
        let mut output = BufReader::new(child.stdout.take().ok_or("missing worker stdout")?);
        let mut ready = String::new();
        if output.read_line(&mut ready)? == 0 || ready.trim() != "ready" {
            return Err(format!("worker did not initialize: {ready}").into());
        }
        println!("resident_ready_s {:.6}", started.elapsed().as_secs_f64());
        let mut pings = Vec::new();
        for _ in 0..50 {
            let t = Instant::now();
            exchange(&mut input, &mut output, "ping")?;
            pings.push(t.elapsed().as_secs_f64());
        }
        pings.sort_by(f64::total_cmp);
        println!("ipc_ping_median_ms {:.6}", pings[25] * 1000.0);
        for line in plan.lines().map(str::trim).filter(|s| !s.is_empty() && !s.starts_with('#')) {
            let fields: Vec<_> = line.split_whitespace().collect();
            if let ["size", dimensions] = fields.as_slice() {
                println!("{}", exchange(&mut input, &mut output, &format!("size {dimensions}"))?);
                continue;
            }
            if let ["case", path] = fields.as_slice() {
                println!("{}", exchange(&mut input, &mut output, &format!("case {path}"))?);
                continue;
            }
            if let ["sr", scale] = fields.as_slice() {
                println!("{}", exchange(&mut input, &mut output, &format!("sr {scale}"))?);
                continue;
            }
            if fields == ["tune"] {
                exchange(&mut input, &mut output, "tune")?;
                continue;
            }
            if let ["verify", left, right] = fields.as_slice() {
                println!("{left} {right}: {}", exchange(&mut input, &mut output, line)?);
                continue;
            }
            let [name, mode, kernel, chunks, action, rest @ ..] = fields.as_slice() else {
                return Err(format!("invalid plan row: {line}").into());
            };
            let drop = match rest {
                [] => String::new(),
                [layers] => format!(" {layers}"),
                _ => return Err(format!("invalid plan row: {line}").into()),
            };
            let total: usize = chunks.parse()?;
            if !matches!(*action, "complete" | "profile" | "profile_steady" | "cancel") {
                return Err(format!("invalid plan action: {action}").into());
            }
            if *mode == "native" && *action != "complete" {
                return Err("native mode runs a whole request".into());
            }
            let t = Instant::now();
            exchange(&mut input, &mut output, &format!("start {name} {mode} {kernel} {chunks}{drop}"))?;
            let count = match *action {
                "profile" => 3.min(total),
                "profile_steady" => 12.min(total),
                "cancel" => 1,
                _ => total,
            };
            if *mode == "native" {
                let value = exchange(&mut input, &mut output, "run")?;
                if value != format!("ok chunk {total} {total}") {
                    return Err(format!("incomplete native request: {value}").into());
                }
            } else {
                for i in 1..=count {
                    let command = if matches!(*action, "profile" | "profile_steady") && i == count {
                        "profile"
                    } else {
                        "advance"
                    };
                    let value = exchange(&mut input, &mut output, command)?;
                    if value != format!("ok chunk {i} {total}") {
                        return Err(format!("out-of-order chunk reply: {value}").into());
                    }
                }
            }
            let end = if *action == "complete" { "finish" } else { "cancel" };
            let status = exchange(&mut input, &mut output, end)?;
            println!("session {name} {status} dispatch_wall_s {:.6}", t.elapsed().as_secs_f64());
        }
        exchange(&mut input, &mut output, "quit")?;
        Ok(())
    })();
    if result.is_err() {
        // Dropping input sends EOF so the worker can clean up its encoder and session.
        child.wait()?;
        return result;
    }
    if !child.wait()?.success() {
        return Err("worker exited unsuccessfully".into());
    }
    Ok(())
}

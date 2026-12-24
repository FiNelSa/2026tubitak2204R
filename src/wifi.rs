//! Wi-Fi settings through NetworkManager. The password goes over stdin, never into arguments or logs.
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use std::io::Write;
use std::net::UdpSocket;
use std::process::{Command, Stdio};

const NMCLI: &str = "/usr/bin/nmcli";

fn run(args: &[&str], secret: Option<&str>) -> Result<String> {
    let mut child = Command::new("timeout")
        .arg("45")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let (Some(mut stdin), Some(secret)) = (child.stdin.take(), secret) {
        let _ = writeln!(stdin, "{secret}"); // nmcli may exit without asking
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        let text = if out.stderr.is_empty() { &out.stdout } else { &out.stderr };
        let text = String::from_utf8_lossy(text).trim().to_string();
        bail!("{}", if text.is_empty() { "nmcli hatasi".into() } else { text });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The Pi's LAN address; nothing is sent.
pub fn local_ip() -> String {
    UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| s.connect("8.8.8.8:80").and_then(|_| s.local_addr()))
        .map(|a| a.ip().to_string())
        .unwrap_or_default()
}

pub fn scan() -> Result<Value> {
    // These arguments must match the sudoers rule written by install.sh.
    let list = ["sudo", "-n", NMCLI, "-t", "-e", "no", "-f", "SSID", "device", "wifi", "list", "--rescan", "yes"];
    let out = run(&list, None)?;
    let active = run(&[NMCLI, "-t", "-e", "no", "-f", "ACTIVE,SSID", "device", "wifi"], None)?;
    let mut networks: Vec<&str> = vec![];
    for ssid in out.lines().filter(|l| !l.is_empty()) {
        if !networks.contains(&ssid) {
            networks.push(ssid);
        }
    }
    let current = active.lines().find_map(|l| l.strip_prefix("yes:")).unwrap_or("");
    Ok(json!({"current": current, "networks": networks}))
}

pub fn connect(ssid: &str, password: &str) -> Result<String> {
    ensure!(!ssid.is_empty(), "ag adi bos");
    run(&["sudo", "-n", NMCLI, "--wait", "30", "--ask", "device", "wifi", "connect", ssid], Some(password))?;
    Ok(format!("{ssid} agina baglandi"))
}

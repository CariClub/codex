#![cfg(unix)]

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use codex_rmcp_client::ElicitationAction;
use codex_rmcp_client::ElicitationResponse;
use codex_rmcp_client::LocalStdioServerLauncher;
use codex_rmcp_client::McpProtocolMode;
use codex_rmcp_client::RmcpClient;
use futures::FutureExt as _;
use rmcp::model::ClientCapabilities;
use rmcp::model::Implementation;
use rmcp::model::InitializeRequestParams;
use rmcp::model::ProtocolVersion;
use serde_json::json;

fn stdio_server_bin() -> Result<std::path::PathBuf> {
    codex_utils_cargo_bin::cargo_bin("test_stdio_server").map_err(Into::into)
}

fn init_params() -> InitializeRequestParams {
    InitializeRequestParams::new(
        ClientCapabilities::default(),
        Implementation::new("codex-test", "0.0.0-test").with_title("Codex rmcp shutdown test"),
    )
    .with_protocol_version(ProtocolVersion::V_2025_06_18)
}

fn process_exists(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
        && stat
            .rsplit_once(')')
            .and_then(|(_, fields)| fields.split_whitespace().next())
            == Some("Z")
    {
        return false;
    }

    std::process::Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

async fn wait_for_pid_file(path: &Path) -> Result<u32> {
    for _ in 0..50 {
        match fs::read_to_string(path) {
            Ok(content) => {
                let trimmed = content.trim();
                if trimmed.is_empty() {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }

                let pid = trimmed
                    .parse::<u32>()
                    .with_context(|| format!("failed to parse pid from {}", path.display()))?;
                return Ok(pid);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Err(error) => {
                return Err(error).with_context(|| format!("failed to read {}", path.display()));
            }
        }
    }

    anyhow::bail!("timed out waiting for child pid file at {}", path.display());
}

async fn wait_for_process_exit(pid: u32) -> Result<()> {
    for _ in 0..50 {
        if !process_exists(pid) {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    anyhow::bail!("process {pid} still running after timeout");
}

async fn wait_for_file(path: &Path) -> Result<()> {
    for _ in 0..100 {
        if path.exists() {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    anyhow::bail!("timed out waiting for marker file at {}", path.display());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn drop_kills_wrapper_process_group() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let child_pid_file = temp_dir.path().join("child.pid");
    let child_pid_file_str = child_pid_file.to_string_lossy().into_owned();

    let client = RmcpClient::new_stdio_client(
        OsString::from("/bin/sh"),
        vec![
            OsString::from("-c"),
            OsString::from(
                "sleep 300 & child_pid=$!; echo \"$child_pid\" > \"$CHILD_PID_FILE\"; cat >/dev/null",
            ),
        ],
        Some(HashMap::from([(
            OsString::from("CHILD_PID_FILE"),
            OsString::from(child_pid_file_str),
        )])),
        &[],
        /*cwd*/ None,
        Arc::new(LocalStdioServerLauncher::new(std::env::current_dir()?)),
    )
    .await?;

    let grandchild_pid = wait_for_pid_file(&child_pid_file).await?;
    assert!(
        process_exists(grandchild_pid),
        "expected grandchild process {grandchild_pid} to be running before dropping client"
    );

    drop(client);

    wait_for_process_exit(grandchild_pid).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_kills_initialized_stdio_server_with_in_flight_operation() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let server_pid_file = temp_dir.path().join("server.pid");
    let server_pid_file_str = server_pid_file.to_string_lossy().into_owned();

    let client = Arc::new(
        RmcpClient::new_stdio_client(
            stdio_server_bin()?.into(),
            Vec::<OsString>::new(),
            Some(HashMap::from([(
                OsString::from("MCP_TEST_PID_FILE"),
                OsString::from(server_pid_file_str),
            )])),
            &[],
            /*cwd*/ None,
            Arc::new(LocalStdioServerLauncher::new(std::env::current_dir()?)),
        )
        .await?,
    );

    client
        .initialize(
            init_params(),
            Some(Duration::from_secs(5)),
            Box::new(|_, _| {
                async {
                    Ok(ElicitationResponse {
                        action: ElicitationAction::Accept,
                        content: Some(json!({})),
                        meta: None,
                    })
                }
                .boxed()
            }),
        )
        .await?;

    let server_pid = wait_for_pid_file(&server_pid_file).await?;
    assert!(
        process_exists(server_pid),
        "expected MCP server process {server_pid} to be running before shutdown"
    );

    let call_client = Arc::clone(&client);
    let call_task = tokio::spawn(async move {
        call_client
            .call_tool(
                "sync".to_string(),
                Some(json!({ "sleep_after_ms": 300_000 })),
                /*meta*/ None,
                Some(Duration::from_secs(300)),
            )
            .await
    });
    tokio::time::sleep(Duration::from_millis(200)).await;

    client.shutdown().await;

    wait_for_process_exit(server_pid).await?;
    let _ = tokio::time::timeout(Duration::from_secs(5), call_task).await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn twenty_shutdown_cycles_close_stdin_and_bound_slow_eof() -> Result<()> {
    const CYCLE_COUNT: usize = 20;
    const SLOW_EOF_CYCLE: usize = CYCLE_COUNT - 1;

    let server = stdio_server_bin()?;
    let temp_dir = tempfile::tempdir()?;
    for cycle in 0..CYCLE_COUNT {
        let server_pid_file = temp_dir.path().join(format!("server-{cycle}.pid"));
        let eof_marker_file = temp_dir.path().join(format!("server-{cycle}.eof"));
        let mut env = HashMap::from([
            (
                OsString::from("MCP_TEST_PID_FILE"),
                server_pid_file.clone().into(),
            ),
            (
                OsString::from("MCP_TEST_EOF_MARKER_FILE"),
                eof_marker_file.clone().into(),
            ),
        ]);
        let protocol_mode = if cycle % 2 == 0 {
            McpProtocolMode::Legacy
        } else {
            env.insert(
                OsString::from("CODEX_MCP_PROTOCOL_VERSION"),
                OsString::from("2026-07-28"),
            );
            McpProtocolMode::V20260728
        };
        if cycle == SLOW_EOF_CYCLE {
            env.insert(
                OsString::from("MCP_TEST_EOF_DELAY_MS"),
                OsString::from("300000"),
            );
        }

        let client = RmcpClient::new_stdio_client_with_protocol_mode(
            server.clone().into(),
            Vec::new(),
            Some(env),
            &[],
            /*cwd*/ None,
            Arc::new(LocalStdioServerLauncher::new(std::env::current_dir()?)),
            protocol_mode,
        )
        .await?;
        client
            .initialize(
                init_params(),
                Some(Duration::from_secs(5)),
                Box::new(|_, _| {
                    async {
                        Ok(ElicitationResponse {
                            action: ElicitationAction::Accept,
                            content: Some(json!({})),
                            meta: None,
                        })
                    }
                    .boxed()
                }),
            )
            .await?;

        let server_pid = wait_for_pid_file(&server_pid_file).await?;
        assert!(
            process_exists(server_pid),
            "expected cycle {cycle} MCP process {server_pid} to be running before shutdown"
        );

        let shutdown_started = Instant::now();
        client.shutdown().await;
        let shutdown_elapsed = shutdown_started.elapsed();

        assert!(
            eof_marker_file.exists(),
            "cycle {cycle} MCP server did not observe stdin EOF"
        );
        wait_for_process_exit(server_pid).await?;
        if cycle == SLOW_EOF_CYCLE {
            assert!(
                shutdown_elapsed >= Duration::from_secs(14),
                "slow-EOF cycle bypassed the 15-second await: {shutdown_elapsed:?}"
            );
            assert!(
                shutdown_elapsed < Duration::from_secs(20),
                "slow-EOF cycle exceeded the bounded shutdown: {shutdown_elapsed:?}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn linux_parent_death_terminates_stdio_server() -> Result<()> {
    if !cfg!(target_os = "linux") {
        return Ok(());
    }

    let temp_dir = tempfile::tempdir()?;
    let server_pid_file = temp_dir.path().join("parent-death-server.pid");
    let helper_ready_file = temp_dir.path().join("parent-death-helper.ready");
    let mut helper = tokio::process::Command::new(std::env::current_exe()?)
        .args(["parent_death_helper", "--exact", "--ignored", "--nocapture"])
        .env("MCP_TEST_PARENT_DEATH_SERVER_PID_FILE", &server_pid_file)
        .env(
            "MCP_TEST_PARENT_DEATH_HELPER_READY_FILE",
            &helper_ready_file,
        )
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    wait_for_file(&helper_ready_file).await?;
    let server_pid = wait_for_pid_file(&server_pid_file).await?;
    assert!(
        process_exists(server_pid),
        "expected MCP process {server_pid} to be running before its parent died"
    );

    helper.kill().await?;
    wait_for_process_exit(server_pid).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "spawned by linux_parent_death_terminates_stdio_server"]
async fn parent_death_helper() -> Result<()> {
    let server_pid_file = std::env::var_os("MCP_TEST_PARENT_DEATH_SERVER_PID_FILE")
        .context("missing MCP_TEST_PARENT_DEATH_SERVER_PID_FILE")?;
    let helper_ready_file = std::env::var_os("MCP_TEST_PARENT_DEATH_HELPER_READY_FILE")
        .context("missing MCP_TEST_PARENT_DEATH_HELPER_READY_FILE")?;
    let client = RmcpClient::new_stdio_client(
        stdio_server_bin()?.into(),
        Vec::new(),
        Some(HashMap::from([(
            OsString::from("MCP_TEST_PID_FILE"),
            server_pid_file,
        )])),
        &[],
        /*cwd*/ None,
        Arc::new(LocalStdioServerLauncher::new(std::env::current_dir()?)),
    )
    .await?;
    client
        .initialize(
            init_params(),
            Some(Duration::from_secs(5)),
            Box::new(|_, _| {
                async {
                    Ok(ElicitationResponse {
                        action: ElicitationAction::Accept,
                        content: Some(json!({})),
                        meta: None,
                    })
                }
                .boxed()
            }),
        )
        .await?;
    fs::write(helper_ready_file, "ready")?;

    std::future::pending::<()>().await;
    Ok(())
}

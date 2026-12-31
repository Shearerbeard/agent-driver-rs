//! CLI chat client with agentic tool loop and optional MCP server support
//!
//! This chat client demonstrates the agent-driver-rs library with:
//! - Streaming responses via the `AgentLoop`
//! - Dynamic tool calling (agent loop handles tool execution automatically)
//! - Optional MCP server connections for additional tools
//!
//! # Examples
//!
//! ```bash
//! # Basic chat
//! PROVIDER=openrouter cargo run --features openrouter --bin chat
//!
//! # With MCP server
//! PROVIDER=openrouter cargo run --features "openrouter mcp" --bin chat -- \
//!     --mcp "npx -y @anthropic/mcp-server-time"
//!
//! # With MCP config file
//! PROVIDER=openrouter cargo run --features "openrouter mcp" --bin chat -- \
//!     --mcp-config servers.json
//! ```
//!
//! Inside the chat, `/image <path or URL>` attaches an image to the next
//! message. `--tool-image-policy` sets what happens to an image a tool
//! returns on a provider whose tool messages are text-only.

use std::io::{self, BufRead as _, Write as _};
use std::sync::Arc;

use clap::Parser;

use agent_driver::{
    ContentBlock, ImageMediaType, ImageSource, Message, ModelId, Role, SessionBuilder,
    SystemPrompt, ToolImagePolicy,
    agent::{AgentEvent, AgentLoop, AgentLoopConfig, AgentObserver, MaxToolDepth},
    config::ProviderConfig,
    provider::{CompletionConfig, Provider},
};

/// CLI arguments
#[derive(Parser, Debug)]
#[command(name = "chat", about = "Agentic chat client for agent-driver-rs")]
struct Args {
    /// MCP server commands (e.g., "npx -y @anthropic/mcp-server-time")
    /// Can be specified multiple times for multiple servers
    #[arg(long = "mcp", value_name = "COMMAND")]
    mcp_servers: Vec<String>,

    /// MCP HTTP server URLs (e.g., "<http://localhost:8000/mcp>")
    /// Can be specified multiple times for multiple servers
    #[cfg(feature = "mcp-http")]
    #[arg(long = "mcp-http", value_name = "URL")]
    mcp_http_servers: Vec<String>,

    /// Path to MCP server config file (JSON)
    #[cfg(feature = "mcp")]
    #[arg(long = "mcp-config", value_name = "PATH")]
    mcp_config: Option<String>,

    /// Maximum tool execution depth (default: 25)
    #[arg(long, default_value = "25")]
    max_tool_depth: u32,

    /// What to do with an image a tool returns when the provider's tool
    /// messages are text-only (OpenAI Chat, OpenRouter, Ollama)
    #[arg(long, value_enum, default_value = "hoist")]
    tool_image_policy: ToolImagePolicyArg,
}

/// Command-line form of [`ToolImagePolicy`]
#[derive(clap::ValueEnum, Debug, Clone, Copy)]
enum ToolImagePolicyArg {
    /// Attach the images in a user message after the tool results
    Hoist,
    /// Replace each image with a text marker
    Marker,
    /// Fail the tool call
    Error,
}

impl From<ToolImagePolicyArg> for ToolImagePolicy {
    fn from(arg: ToolImagePolicyArg) -> Self {
        match arg {
            ToolImagePolicyArg::Hoist => Self::Hoist,
            ToolImagePolicyArg::Marker => Self::Marker,
            ToolImagePolicyArg::Error => Self::Error,
        }
    }
}

/// Load an image for `/image`: an `http`/`https` URL is passed through
/// unfetched, anything else is read as a file whose extension gives the type.
fn load_image(target: &str) -> Result<ImageSource, Box<dyn std::error::Error>> {
    let lowercase = target.to_ascii_lowercase();
    if lowercase.starts_with("http://") || lowercase.starts_with("https://") {
        return Ok(ImageSource::url(target)?);
    }
    let path = std::path::Path::new(target);
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .ok_or("the file needs an extension: png, jpg, jpeg, gif or webp")?;
    let media_type: ImageMediaType = format!("image/{}", extension.to_ascii_lowercase()).parse()?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read '{target}': {e}"))?;
    Ok(ImageSource::from_bytes(media_type, &bytes)?)
}

/// Observer that prints streaming output to stdout
struct ChatObserver;

#[async_trait::async_trait]
impl AgentObserver for ChatObserver {
    async fn on_event(&self, event: &AgentEvent) {
        let mut stdout = io::stdout();
        match event {
            AgentEvent::TextDelta { text } => {
                print!("{text}");
                drop(stdout.flush());
            }
            AgentEvent::ThinkingDelta { thinking } => {
                // Show thinking in dim style
                print!("\x1b[2m{thinking}\x1b[0m");
                drop(stdout.flush());
            }
            AgentEvent::ToolCallStart { name, .. } => {
                eprintln!("\x1b[33m[calling tool: {name}]\x1b[0m");
            }
            AgentEvent::ToolCallComplete {
                name,
                result,
                is_error,
                ..
            } => {
                let result = truncate(result, 200);
                if *is_error {
                    eprintln!("\x1b[31m[tool {name} error: {result}]\x1b[0m");
                } else {
                    eprintln!("\x1b[32m[tool {name} done: {result}]\x1b[0m");
                }
            }
            AgentEvent::IterationStart { iteration } => {
                eprintln!("\x1b[2m[tool iteration {iteration}]\x1b[0m");
            }
            AgentEvent::LoopComplete {
                reason,
                total_iterations,
            } if *total_iterations > 0 => {
                eprintln!(
                    "\x1b[2m[loop done: {reason}, {total_iterations} tool iteration(s)]\x1b[0m"
                );
            }
            AgentEvent::LoopComplete { .. } | AgentEvent::IterationComplete { .. } => {}
            // AgentEvent is #[non_exhaustive] — wildcard needed for forward compatibility
            #[allow(
                clippy::wildcard_enum_match_arm,
                reason = "AgentEvent is #[non_exhaustive]"
            )]
            _ => {}
        }
    }
}

#[allow(
    clippy::string_slice,
    reason = "boundary is validated by is_char_boundary loop above"
)]
fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_owned()
    } else {
        // Find a char boundary at or before `max` to avoid panicking on multi-byte UTF-8
        let mut boundary = max;
        while boundary > 0 && !s.is_char_boundary(boundary) {
            boundary -= 1;
        }
        format!("{}...", &s[..boundary])
    }
}

/// MCP server config file format
#[cfg(feature = "mcp")]
#[derive(serde::Deserialize)]
struct McpConfigFile {
    servers: Vec<McpServerEntry>,
}

#[cfg(feature = "mcp")]
#[derive(serde::Deserialize)]
struct McpServerEntry {
    name: String,
    command: String,
    #[serde(default)]
    args: Vec<String>,
}

/// Keepalive container for MCP connections so child processes don't get dropped
#[cfg(feature = "mcp")]
#[allow(dead_code, reason = "held to keep MCP child processes alive via Drop")]
struct McpKeepAlive {
    connections: Vec<agent_driver::tool::McpConnection>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ── Logging ──────────────────────────────────────────────────────
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    let args = Args::parse();

    // ── Configuration ─────────────────────────────────────────────────
    let config = ProviderConfig::from_env().map_err(|e| {
        eprintln!("Configuration error: {e}");
        eprintln!(
            "\nSet PROVIDER env var to one of: anthropic, openai, bedrock, openrouter, ollama"
        );
        eprintln!("Then set the corresponding API key (e.g., ANTHROPIC_API_KEY)");
        e
    })?;

    config.validate()?;

    println!("Using provider: {}", config.provider_kind());

    // ── Provider creation ──────────────────────────────────────────────
    let (provider, model_id, completion_config) = create_provider(config).await?;
    let completion_config = completion_config.with_tool_image_policy(args.tool_image_policy.into());

    println!("Using model: {model_id}");

    // ── Session setup ──────────────────────────────────────────────────
    let session = SessionBuilder::new()
        .provider(provider)
        .model(model_id)
        .completion_config(completion_config)
        .system_prompt(SystemPrompt::new(
            "You are a helpful assistant. Be concise and direct in your responses. \
             When you have tools available, use them to answer questions accurately.",
        ))
        .build()
        .await?;

    // ── MCP server connections (optional) ─────────────────────────────
    #[cfg(feature = "mcp")]
    let _mcp_keepalive = setup_mcp_connections(&args, &session).await?;

    #[cfg(not(feature = "mcp"))]
    if !args.mcp_servers.is_empty() {
        eprintln!("Warning: --mcp flag requires the 'mcp' feature. Recompile with --features mcp");
    }

    // ── Show registered tools ─────────────────────────────────────────
    let tools = session.list_tools().await;
    if !tools.is_empty() {
        println!("Registered tools: {}", tools.len());
        for tool in &tools {
            println!("  - {} ({})", tool.name, tool.description);
        }
    }

    println!("Type your messages below. Press Ctrl+C to exit.\n");

    // ── Agent loop config ─────────────────────────────────────────────
    let agent_config = AgentLoopConfig {
        max_tool_depth: MaxToolDepth::new(args.max_tool_depth)?,
        continue_on_tool_error: true,
        ..Default::default()
    };

    // ── Main chat REPL ────────────────────────────────────────────────
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    // Images queued by /image, sent with the next message.
    let mut pending_images: Vec<ImageSource> = Vec::new();

    loop {
        print!("> ");
        stdout.flush()?;

        let mut input = String::new();
        if stdin.lock().read_line(&mut input)? == 0 {
            // EOF
            break;
        }

        let input = input.trim();
        if input.is_empty() {
            continue;
        }

        // Handle special commands
        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/clear" {
            session.clear_messages().await;
            pending_images.clear();
            println!("Conversation cleared.");
            continue;
        }
        if let Some(target) = input
            .strip_prefix("/image")
            .filter(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            let target = target.trim();
            if target.is_empty() {
                println!("Usage: /image <path or http(s) URL>");
                continue;
            }
            match load_image(target) {
                Ok(source) => {
                    println!("Attached {source}. It is sent with your next message.");
                    pending_images.push(source);
                }
                Err(e) => eprintln!("Could not attach image: {e}"),
            }
            continue;
        }
        if input == "/tools" {
            let tools = session.list_tools().await;
            if tools.is_empty() {
                println!("No tools registered.");
            } else {
                println!("Registered tools ({}):", tools.len());
                for tool in &tools {
                    println!("  - {} — {}", tool.name, tool.description);
                }
            }
            continue;
        }
        if input == "/help" {
            println!("Commands:");
            println!("  /quit, /exit - Exit the chat");
            println!("  /clear       - Clear conversation history");
            println!("  /image <src> - Attach an image file or URL to the next message");
            println!("  /tools       - List registered tools");
            println!("  /help        - Show this help");
            continue;
        }

        // Run the agent loop. The images go after the text, and are dropped
        // from the queue whether or not the turn succeeds.
        let mut content = vec![ContentBlock::text(input)];
        let sent_images = !pending_images.is_empty();
        content.extend(pending_images.drain(..).map(ContentBlock::image));
        println!();
        match AgentLoop::new(&session)
            .with_config(agent_config.clone())
            .with_observer(ChatObserver)
            .run_message(Message::new(Role::User, content))
            .await
        {
            Ok(outcome) => {
                if let Some(usage) = outcome.final_response.metadata.usage {
                    println!(
                        "\n\x1b[2m[{} input, {} output tokens]\x1b[0m",
                        usage.input_tokens, usage.output_tokens
                    );
                }
                println!();
            }
            Err(e) => {
                eprintln!("\nError: {e}");
                if sent_images {
                    // A message the provider rejected stays in history and
                    // is resent with every later turn.
                    eprintln!("If later messages fail the same way, use /clear to drop the image.");
                }
                println!();
            }
        }
    }

    println!("Goodbye!");
    session.shutdown().await;

    Ok(())
}

/// Create a provider, model ID, and completion config from the unified config enum.
async fn create_provider(
    config: ProviderConfig,
) -> Result<(Arc<dyn Provider>, ModelId, CompletionConfig), Box<dyn std::error::Error>> {
    match config {
        ProviderConfig::Anthropic(cfg) => {
            let model_id = ModelId::new(cfg.model.as_str())?;
            let completion_config = CompletionConfig {
                max_tokens: cfg.max_tokens,
                temperature: cfg.temperature,
                stop_sequences: vec![],
                ..CompletionConfig::default()
            };
            let provider = agent_driver::provider::AnthropicProvider::new(cfg)?;
            Ok((Arc::new(provider), model_id, completion_config))
        }
        #[cfg(feature = "openai")]
        ProviderConfig::OpenAi(cfg) => {
            let model_id = ModelId::new(cfg.model.as_str())?;
            let completion_config = CompletionConfig {
                max_tokens: cfg.max_tokens,
                temperature: cfg.temperature,
                stop_sequences: vec![],
                ..CompletionConfig::default()
            };
            let provider = agent_driver::provider::OpenAiProvider::new(cfg)?;
            Ok((Arc::new(provider), model_id, completion_config))
        }
        #[cfg(feature = "bedrock")]
        ProviderConfig::Bedrock(cfg) => {
            let model_id = ModelId::new(cfg.model.model_id())?;
            let completion_config = CompletionConfig {
                max_tokens: cfg.max_tokens,
                temperature: cfg.temperature,
                stop_sequences: vec![],
                ..CompletionConfig::default()
            };
            let provider = agent_driver::provider::BedrockProvider::new(cfg).await?;
            Ok((Arc::new(provider), model_id, completion_config))
        }
        #[cfg(feature = "openrouter")]
        ProviderConfig::OpenRouter(cfg) => {
            let model_id = ModelId::new(cfg.model.as_str())?;
            let completion_config = CompletionConfig {
                max_tokens: cfg.max_tokens,
                temperature: cfg.temperature,
                stop_sequences: vec![],
                ..CompletionConfig::default()
            };
            let provider = agent_driver::provider::OpenRouterProvider::new(cfg)?;
            Ok((Arc::new(provider), model_id, completion_config))
        }
        #[cfg(feature = "ollama")]
        ProviderConfig::Ollama(cfg) => {
            let model_id = ModelId::new(cfg.model.as_str())?;
            let completion_config = CompletionConfig {
                max_tokens: cfg.max_tokens.unwrap_or_default(),
                temperature: cfg.temperature,
                stop_sequences: vec![],
                ..CompletionConfig::default()
            };
            let provider = agent_driver::provider::OllamaProvider::new(cfg)?;
            Ok((Arc::new(provider), model_id, completion_config))
        }
        #[allow(
            unreachable_patterns,
            reason = "reachable only when some provider features are disabled"
        )]
        _ => Err("Provider not enabled in features".into()),
    }
}

/// Connect to MCP servers from CLI args and config file using parallel setup.
///
/// Returns a keepalive handle that must be held for the duration of the session
/// to prevent the child processes from being dropped.
#[cfg(feature = "mcp")]
async fn setup_mcp_connections(
    args: &Args,
    session: &agent_driver::Session,
) -> Result<McpKeepAlive, Box<dyn std::error::Error>> {
    use agent_driver::tool::McpServerSpec;

    let mut manager = agent_driver::tool::McpManager::new();

    // Collect all stdio specs from CLI --mcp args and --mcp-config file
    let mut stdio_specs = Vec::new();

    for (i, server_cmd) in args.mcp_servers.iter().enumerate() {
        let parts: Vec<&str> = server_cmd.split_whitespace().collect();
        if parts.is_empty() {
            eprintln!("Warning: empty MCP server command, skipping");
            continue;
        }
        let name = format!("mcp-{i}");
        eprintln!("Connecting to MCP server '{name}': {server_cmd}");
        stdio_specs.push(McpServerSpec {
            name,
            command: parts[0].to_owned(),
            args: parts[1..]
                .iter()
                .map(std::string::ToString::to_string)
                .collect(),
        });
    }

    // From --mcp-config file
    if let Some(config_path) = &args.mcp_config {
        let content = std::fs::read_to_string(config_path)
            .map_err(|e| format!("Failed to read MCP config '{config_path}': {e}"))?;
        let config_file: McpConfigFile = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse MCP config '{config_path}': {e}"))?;

        for entry in config_file.servers {
            eprintln!(
                "Connecting to MCP server '{}': {} {}",
                entry.name,
                entry.command,
                entry.args.join(" ")
            );
            stdio_specs.push(McpServerSpec {
                name: entry.name,
                command: entry.command,
                args: entry.args,
            });
        }
    }

    // Connect all stdio servers in parallel
    if !stdio_specs.is_empty() {
        let errors = manager.connect_all_stdio(stdio_specs).await;
        for (name, err) in errors {
            eprintln!("  Warning: failed to connect to MCP server '{name}': {err}");
        }
    }

    // Connect all HTTP servers in parallel
    #[cfg(feature = "mcp-http")]
    if !args.mcp_http_servers.is_empty() {
        use agent_driver::tool::McpHttpSpec;

        let http_specs: Vec<_> = args
            .mcp_http_servers
            .iter()
            .enumerate()
            .map(|(i, url)| {
                let name = format!("mcp-http-{i}");
                eprintln!("Connecting to MCP HTTP server '{name}': {url}");
                McpHttpSpec {
                    name,
                    uri: url.clone(),
                }
            })
            .collect();

        let errors = manager.connect_all_http(http_specs).await;
        for (name, err) in errors {
            eprintln!("  Warning: failed to connect to MCP HTTP server '{name}': {err}");
        }
    }

    // Sync tools from all connected servers concurrently
    let (total, sync_errors) = manager
        .sync_all_tools_concurrent(session.tool_registry())
        .await;
    if total > 0 {
        eprintln!(
            "  Discovered {} tools from {} server(s)",
            total,
            manager.server_count()
        );
    }
    for err in sync_errors {
        eprintln!("  Warning: failed to discover tools: {err}");
    }

    Ok(McpKeepAlive {
        connections: manager.into_connections(),
    })
}

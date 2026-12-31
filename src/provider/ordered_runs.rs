//! Order-preserving block bookkeeping for OpenAI-compatible streams.
//!
//! Compatible endpoints interleave text, thinking, and tool deltas and may
//! announce a tool id after its name or arguments. Runs are created in
//! first-seen order, so collected blocks follow arrival order rather than
//! provider indexes.

use std::collections::HashMap;

use serde_json::{Value as JsonValue, json};

use crate::error::StreamError;
use crate::streaming::{ContentBlockType, StreamDelta, StreamEvent};
use crate::types::{ContentBlock, ToolCallId, ToolName};

#[derive(Default)]
pub(crate) struct OrderedRuns {
    runs: Vec<Run>,
    current_text: Option<usize>,
    current_thinking: Option<usize>,
    details_run: Option<usize>,
    tool_runs: HashMap<usize, usize>,
}

struct Run {
    kind: RunKind,
    text: String,
    details: Vec<JsonValue>,
    tool_id: Option<String>,
    tool_name: Option<ToolName>,
    tool_arguments: String,
    pending_arguments: Vec<String>,
    tool_announced: bool,
    live_started: bool,
    live_stopped: bool,
}

#[derive(Clone, Copy)]
enum RunKind {
    Text,
    Thinking,
    Details,
    Tool,
}

impl RunKind {
    const fn live_block_type(self) -> Option<ContentBlockType> {
        match self {
            Self::Text => Some(ContentBlockType::Text),
            Self::Thinking => Some(ContentBlockType::Thinking),
            Self::Details | Self::Tool => None,
        }
    }
}

impl Run {
    fn new(kind: RunKind) -> Self {
        Self {
            kind,
            text: String::new(),
            details: Vec::new(),
            tool_id: None,
            tool_name: None,
            tool_arguments: String::new(),
            pending_arguments: Vec::new(),
            tool_announced: false,
            live_started: false,
            live_stopped: false,
        }
    }

    fn to_content_block(&self) -> Option<ContentBlock> {
        match self.kind {
            RunKind::Text => {
                if self.text.is_empty() {
                    None
                } else {
                    Some(ContentBlock::Text {
                        text: self.text.clone(),
                    })
                }
            }
            RunKind::Thinking => {
                if self.text.is_empty() {
                    None
                } else {
                    Some(ContentBlock::Thinking {
                        text: self.text.clone(),
                    })
                }
            }
            RunKind::Details => {
                if self.details.is_empty() {
                    None
                } else {
                    Some(ContentBlock::OpenRouterReasoningDetails {
                        details: self.details.clone(),
                    })
                }
            }
            RunKind::Tool => {
                let id = self.tool_id.as_ref()?;
                let name = self.tool_name.as_ref()?;
                let input = if self.tool_arguments.is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(&self.tool_arguments).unwrap_or_else(|_| json!({}))
                };
                Some(ContentBlock::ToolUse {
                    id: ToolCallId::new(id.as_str()),
                    name: name.clone(),
                    input,
                })
            }
        }
    }
}

impl OrderedRuns {
    pub(crate) fn push_text(
        &mut self,
        text: &str,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) {
        let index = match self.current_text {
            Some(index) => index,
            None => {
                if let Some(index) = self.current_thinking.take() {
                    self.end_run(index, events);
                }
                let index = self.push_run(RunKind::Text, events);
                self.current_text = Some(index);
                index
            }
        };
        self.runs[index].text.push_str(text);
        events.push(Ok(StreamEvent::Delta(StreamDelta::TextDelta {
            text: text.to_owned(),
        })));
    }

    pub(crate) fn push_thinking(
        &mut self,
        thinking: &str,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) {
        let index = match self.current_thinking {
            Some(index) => index,
            None => {
                if let Some(index) = self.current_text.take() {
                    self.end_run(index, events);
                }
                let index = self.push_run(RunKind::Thinking, events);
                self.current_thinking = Some(index);
                index
            }
        };
        self.runs[index].text.push_str(thinking);
        events.push(Ok(StreamEvent::Delta(StreamDelta::ThinkingDelta {
            thinking: thinking.to_owned(),
        })));
    }

    /// Append each `reasoning_details` frame's objects unchanged to one
    /// ordered block.
    pub(crate) fn push_details(
        &mut self,
        details: &[JsonValue],
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) {
        if details.is_empty() {
            return;
        }
        let run_index = match self.details_run {
            Some(index) => index,
            None => {
                let index = self.push_run(RunKind::Details, events);
                self.details_run = Some(index);
                index
            }
        };
        self.runs[run_index].details.extend_from_slice(details);
    }

    /// A live start is emitted only once both id and name are known, so the
    /// matching `ContentBlockStart` and `ToolUseStart` stay adjacent.
    pub(crate) fn push_tool_delta(
        &mut self,
        provider_index: usize,
        id: Option<&str>,
        name: Option<&ToolName>,
        arguments: Option<&str>,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) {
        let run_index = self.begin_tool_run(provider_index, events);
        {
            let run = &mut self.runs[run_index];
            if let Some(id) = id {
                run.tool_id = Some(id.to_owned());
            }
            if let Some(name) = name {
                run.tool_name = Some(name.clone());
            }
            if let Some(arguments) = arguments {
                if !arguments.is_empty() {
                    run.tool_arguments.push_str(arguments);
                    run.pending_arguments.push(arguments.to_owned());
                }
            }
        }
        self.emit_tool_live(run_index, events);
    }

    pub(crate) fn finish(&self, events: &mut Vec<Result<StreamEvent, StreamError>>) {
        for (index, run) in self.runs.iter().enumerate() {
            if run.live_started && !run.live_stopped {
                events.push(Ok(StreamEvent::ContentBlockStop { index }));
            }
        }
        for (index, block) in self
            .runs
            .iter()
            .filter_map(Run::to_content_block)
            .enumerate()
        {
            events.push(Ok(StreamEvent::BlockComplete { index, block }));
        }
    }

    fn push_run(
        &mut self,
        kind: RunKind,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) -> usize {
        let index = self.runs.len();
        self.runs.push(Run::new(kind));
        if let Some(block_type) = kind.live_block_type() {
            self.runs[index].live_started = true;
            events.push(Ok(StreamEvent::ContentBlockStart { index, block_type }));
        }
        index
    }

    fn end_run(&mut self, index: usize, events: &mut Vec<Result<StreamEvent, StreamError>>) {
        if let Some(run) = self.runs.get_mut(index) {
            if run.live_started && !run.live_stopped {
                run.live_stopped = true;
                events.push(Ok(StreamEvent::ContentBlockStop { index }));
            }
        }
    }

    fn end_text_thinking_runs(&mut self, events: &mut Vec<Result<StreamEvent, StreamError>>) {
        if let Some(index) = self.current_text.take() {
            self.end_run(index, events);
        }
        if let Some(index) = self.current_thinking.take() {
            self.end_run(index, events);
        }
    }

    fn begin_tool_run(
        &mut self,
        provider_index: usize,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) -> usize {
        self.end_text_thinking_runs(events);
        if let Some(index) = self.tool_runs.get(&provider_index) {
            return *index;
        }
        let index = self.push_run(RunKind::Tool, events);
        self.tool_runs.insert(provider_index, index);
        index
    }

    fn emit_tool_live(
        &mut self,
        run_index: usize,
        events: &mut Vec<Result<StreamEvent, StreamError>>,
    ) {
        let run = &mut self.runs[run_index];
        let Some(id) = run.tool_id.clone() else {
            return;
        };
        if !run.tool_announced {
            let Some(name) = run.tool_name.clone() else {
                return;
            };
            if !run.live_started {
                run.live_started = true;
                events.push(Ok(StreamEvent::ContentBlockStart {
                    index: run_index,
                    block_type: ContentBlockType::ToolUse,
                }));
            }
            run.tool_announced = true;
            events.push(Ok(StreamEvent::Delta(StreamDelta::ToolUseStart {
                id: ToolCallId::new(id.as_str()),
                name,
            })));
        }
        for fragment in run.pending_arguments.drain(..) {
            events.push(Ok(StreamEvent::Delta(StreamDelta::ToolInputDelta {
                id: ToolCallId::new(id.as_str()),
                partial_json: fragment,
            })));
        }
    }
}

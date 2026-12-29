"""Reusable plain-text response log with bottom-follow and scroll anchoring."""
import streamlit as st

LOG_HTML = r"""
<div class="response-preview">
  <div class="log-title">Live responses <span>Latest 2,000 tokens</span></div>
  <div class="log-notice" data-notice></div>
  <div class="log-scroll" data-log tabindex="0" role="log" aria-label="Simulation responses"></div>
</div>
"""

LOG_CSS = r"""
.response-preview {color: #eee; background: #080808; border: 1px solid #303030;
  font-family: var(--st-font, sans-serif); height: 500px; box-sizing: border-box;
  display: flex; flex-direction: column;}
.log-title {font-weight: 600; padding: 14px 16px; border-bottom: 1px solid #303030;}
.log-title span {font-size: 12px; color: #aaa; font-weight: 400; float: right;}
.log-notice {font-size: 12px; color: #bcbcbc; padding: 0 16px;}
.log-notice:not(:empty) {padding-top: 8px; padding-bottom: 8px;}
.log-scroll {overflow-y: auto; overflow-x: hidden; min-height: 0; flex: 1;
  padding: 14px 16px; overflow-anchor: none; scrollbar-gutter: stable;}
.log-entry {margin-bottom: 18px;}
.log-label {font-size: 12px; color: #aaa; margin-bottom: 6px; overflow-wrap: anywhere;}
.log-text {white-space: pre-wrap; overflow-wrap: anywhere; font: 13px/1.55 monospace;}
.log-empty {color: #999; font-size: 13px;}
"""

UPDATE_LOG_JS = r"""
function updateResponseLog(root, data) {
  const log = root.querySelector('[data-log]');
  const signature = JSON.stringify([data.attempt_id, data.retry_generation, data.revision, data.live, data.unavailable, data.dropped_updates, data.empty_message, data.preview_notice]);
  if (root.dataset.signature === signature) return;
  const following = !root.dataset.signature || log.scrollHeight - log.scrollTop - log.clientHeight < 32;
  const oldTop = log.scrollTop;
  const anchor = Array.from(log.children).find(node => node.offsetTop + node.offsetHeight > log.offsetTop + oldTop);
  const anchorId = anchor?.dataset.entry;
  const anchorOffset = anchor ? anchor.offsetTop - oldTop : 0;
  root.dataset.signature = signature;
  const title = root.querySelector('.log-title');
  if (title) { title.hidden = !!data.omit_title; title.firstChild.textContent = data.title || 'Live responses '; }
  log.setAttribute('aria-label', data.aria_label || 'Simulation responses');
  root.querySelector('[data-notice]').textContent = data.unavailable
    ? 'Preview unavailable. Execution continues independently.'
    : data.dropped_updates ? 'Some preview updates were skipped to keep execution moving.' : data.preview_notice || '';
  const nodes = (data.entries || []).map((entry, index) => {
    const node = document.createElement('div');
    node.className = 'log-entry';
    node.dataset.entry = entry.fragment_id || entry.call_id;
    const label = document.createElement('div');
    label.className = 'log-label';
    const status = entry.status === 'incomplete' || (!data.live && entry.status === 'streaming')
      ? ' · incomplete' : entry.status === 'streaming' ? ' · generating' : entry.status === 'received' ? ' · received' : '';
    label.textContent = (entry.label || `${entry.element_type} · ${entry.role} · ${entry.element_id}`) + status;
    const text = document.createElement('div');
    text.className = 'log-text';
    text.textContent = entry.text;
    node.append(label, text);
    return node;
  });
  if (!nodes.length) {
    const empty = document.createElement('div');
    empty.className = 'log-empty';
    empty.textContent = data.empty_message || (data.live ? 'Waiting for response text…' : 'No response preview was saved.');
    nodes.push(empty);
  }
  log.replaceChildren(...nodes);
  if (following) log.scrollTop = log.scrollHeight;
  else {
    const retained = Array.from(log.children).find(node => node.dataset.entry === anchorId);
    log.scrollTop = retained ? retained.offsetTop - anchorOffset : oldTop;
  }
}
"""

_LOG = st.components.v2.component("shared_response_preview", html=LOG_HTML, css=LOG_CSS,
    js=UPDATE_LOG_JS + "\nexport default function({parentElement, data}) { updateResponseLog(parentElement.querySelector('.response-preview'), data); }")


def render_response_log(*, key, data, height=500):
    return _LOG(key=key, data=data, height=height)

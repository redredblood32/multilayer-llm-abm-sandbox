"""Retained survey cards: compact progress header, bounded log, retry action."""
import streamlit as st
from .run_progress_panel import RUN_PROGRESS_CSS
from .response_preview import LOG_HTML, LOG_CSS, UPDATE_LOG_JS

_GRID_CSS = """
.survey-grid-shell {container-type: inline-size; width: 100%;}
.survey-board {display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; align-items: start;}
.pair-slot {box-sizing: border-box; min-width: 0; height: 384px; display: flex; flex-direction: column;
  border: 1px solid #303030; background: #080808; color: #eee; overflow: hidden;}
.pair-slot[data-empty="true"] {visibility: hidden;}
.card-host {flex: 0 0 auto; min-width: 0;}
.log-host {flex: 1; min-height: 0; min-width: 0;}
.survey-board .response-preview {height: 100%; border: 0;}
.survey-board .log-scroll {padding: 12px;}
.survey-retry {border-top: 1px solid #303030; padding: 8px 12px; font-family: var(--st-font, sans-serif);}
.survey-retry[hidden] {display: none;}
.survey-retry button {background: #eee; color: #111; border: 0; padding: 6px 12px; cursor: pointer;}
.survey-retry button:disabled {opacity: .5; cursor: default;}
.survey-retry small {display: block; color: #aaa; font-size: 11px; margin-bottom: 6px;}
@container (width >= 496px) {.survey-board {grid-template-columns: repeat(2, minmax(0, 1fr));}}
@container (width >= 752px) {.survey-board {grid-template-columns: repeat(3, minmax(0, 1fr));}}
@container (width >= 1008px) {.survey-board {grid-template-columns: repeat(4, minmax(0, 1fr));}}
"""
_GRID_JS = UPDATE_LOG_JS + """
export default function({parentElement, data, setTriggerValue}) {
  const board = parentElement.querySelector('.survey-board');
  const slots = data.slots || [];
  while (board.children.length > slots.length) board.lastElementChild.remove();
  slots.forEach((pair, index) => {
    let slot = board.children[index];
    if (!slot) {
      slot = document.createElement('section'); slot.className = 'pair-slot'; board.append(slot);
    }
    if (!pair) { slot.dataset.empty = 'true'; return; }
    slot.dataset.empty = 'false';
    if (slot.dataset.agent !== pair.key) {
      slot.dataset.agent = pair.key;
      slot.innerHTML = '<div class="card-host"></div><div class="log-host">' + data.log_html +
        '</div><div class="survey-retry" hidden><small></small><button type="button">Retry</button></div>';
      slot.dataset.progress = '';
    }
    if (slot.dataset.progress !== pair.progress_signature) {
      slot.querySelector('.card-host').innerHTML = pair.progress_html;
      slot.dataset.progress = pair.progress_signature;
    }
    updateResponseLog(slot.querySelector('.response-preview'), {...pair.preview, omit_title: true, preview_notice: ''});
    const action = slot.querySelector('.survey-retry');
    action.hidden = !pair.retry;
    if (pair.retry) {
      const button = action.querySelector('button');
      const identity = JSON.stringify(pair.retry);
      button.disabled = !!pair.retry.disabled || slot.dataset.pendingRetry === identity;
      button.textContent = pair.retry.pending || slot.dataset.pendingRetry === identity ? 'Retry queued' : 'Retry';
      button.setAttribute('aria-label', `Retry agent ${pair.retry.agent_id}`);
      action.querySelector('small').textContent = pair.retry.error || pair.retry.resume_label || (pair.retry.fallback ? 'Resumes the unfinished question.' : '');
      button.onclick = () => {
        slot.dataset.pendingRetry = identity;
        button.disabled = true; button.textContent = 'Retry queued';
        setTriggerValue('retry', pair.retry);
      };
    } else { delete slot.dataset.pendingRetry; }
  });
}
"""
_GRID = st.components.v2.component("survey_progress_grid",
    html='<div class="survey-grid-shell"><div class="survey-board"></div></div>',
    css=RUN_PROGRESS_CSS.replace("<style>", "").replace("</style>", "") + LOG_CSS + _GRID_CSS,
    js=_GRID_JS)


def render_survey_progress_grid(*, key, slots):
    return _GRID(key=key, data={"slots": slots, "log_html": LOG_HTML}, height="content",
                 on_retry_change=lambda: None)

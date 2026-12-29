"""Keep the survey's graph iframe alive until its selected answer changes."""
import streamlit as st

_GRAPH = st.components.v2.component("survey_evidence_graph", html='<iframe title="Survey evidence graph"></iframe>',
    css='iframe {width:100%;height:750px;border:0;display:block;}',
    js='''export default function({parentElement, data}) {
      const frame = parentElement.querySelector('iframe');
      if (frame.dataset.signature !== data.signature) {
        frame.dataset.signature = data.signature;
        frame.srcdoc = data.html;
      }
    }''')


def render_evidence_graph(html, *, key, signature):
    return _GRAPH(key=key, data={"html": html, "signature": signature}, height=750)

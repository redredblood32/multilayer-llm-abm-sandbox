"""AppTest adapter retaining browser-like fragment storage and DOM deltas.

Streamlit 1.63 AppTest constructs a fresh LocalScriptRunner per interaction.
Unlike AppSession it does not retain named fragment registrations. This adapter
only changes test infrastructure; production routing always uses the public API.
"""
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.local_script_runner import LocalScriptRunner, require_widgets_deltas
from streamlit.testing.v1.element_tree import parse_tree_from_messages
from streamlit.runtime.scriptrunner import RerunData
from streamlit.runtime.scriptrunner_utils.script_requests import ScriptRequests


def _replace_superseded_elements(msgs):
    """Drop an element whose path a later block delta reuses.

    A fragment-only run restarts the event-container cursor, so a dialog it
    opens can reuse the path of a style-only ``st.html`` another fragment sent
    there. The browser replaces the node; AppTest's parser would try to graft
    the dialog onto the element and fail.
    """
    later_blocks = set()
    kept = []
    for msg in reversed(msgs):
        if msg.HasField("delta"):
            path = tuple(msg.metadata.delta_path)
            if msg.delta.HasField("new_element") and path in later_blocks:
                continue
            if msg.delta.HasField("add_block"):
                later_blocks.add(path)
        kept.append(msg)
    return kept[::-1]


class FragmentAppTest(AppTest):
    @classmethod
    def from_file(cls, script_path, *, default_timeout=30):
        return cls(Path(script_path), default_timeout=default_timeout)

    def _run(self, *args, **kwargs):
        owner = self
        previous = getattr(self, "fragment_runner", None)

        class PersistentRunner(LocalScriptRunner):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                if previous is not None:
                    self._fragment_storage = previous._fragment_storage
                    for msg in previous.forward_msgs():
                        self.forward_msg_queue.enqueue(msg)
                clear = self.forward_msg_queue.clear

                def clear_subtrees(retain_lifecycle_msgs=False, fragment_ids_this_run=None):
                    # A main-script interaction whose callback redirects to a
                    # keyed fragment rerun starts an app run that is preempted
                    # before any output; the browser keeps its DOM for it.
                    preempted = getattr(self, "_preempted_app_msgs", None)
                    self._preempted_app_msgs = None
                    if fragment_ids_this_run and preempted is not None and not any(
                            m.HasField("delta") for m in self.forward_msgs()):
                        self.forward_msg_queue._queue = preempted + list(self.forward_msgs())
                    if not fragment_ids_this_run:
                        self._preempted_app_msgs = list(self.forward_msgs())
                    # A parent refresh also replaces nested fragment output.
                    # LocalScriptRunner only filters the parent's own fragment ID.
                    roots = [tuple(m.metadata.delta_path) for m in self.forward_msgs()
                             if m.HasField("delta") and fragment_ids_this_run
                             and m.delta.fragment_id in fragment_ids_this_run]
                    clear(retain_lifecycle_msgs, fragment_ids_this_run)
                    if roots:
                        self.forward_msg_queue._queue = [
                            m for m in self.forward_msgs()
                            if not m.HasField("delta") or not any(
                                tuple(m.metadata.delta_path)[:len(root)] == root for root in roots
                            )
                        ]

                self.forward_msg_queue.clear = clear_subtrees
                owner.fragment_runner = self

            def run(self, widget_state=None, query_params=None, timeout=30, page_hash=""):
                previous_values = getattr(owner, "_fragment_widget_values", {})
                changed = [w.id for w in widget_state.widgets
                           if previous_values.get(w.id) != w.SerializeToString()] if widget_state else []
                # Lookup actual widget ownership, including v1 components.
                metadata = self.session_state._state._new_widget_state.widget_metadata
                fragment_ids = {metadata[wid].fragment_id for wid in changed if wid in metadata}
                queue = list(fragment_ids) if len(fragment_ids) == 1 and None not in fragment_ids else []
                self._requests = ScriptRequests()
                self.request_rerun(RerunData(
                    widget_states=widget_state,
                    query_string=urlencode(query_params or {}, doseq=True),
                    page_script_hash=page_hash,
                    fragment_id_queue=queue,
                    is_fragment_scoped_rerun=bool(queue),
                ))
                self.start()
                require_widgets_deltas(self, timeout)
                tree = parse_tree_from_messages(_replace_superseded_elements(self.forward_msgs()))
                tree._runner = owner
                owner._fragment_widget_values = {
                    w.id: w.SerializeToString() for w in tree.get_widget_states().widgets
                }
                return tree

        with patch("streamlit.testing.v1.app_test.LocalScriptRunner", PersistentRunner):
            return super()._run(*args, **kwargs)

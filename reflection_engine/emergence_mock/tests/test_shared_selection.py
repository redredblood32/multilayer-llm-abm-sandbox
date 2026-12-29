"""Plane and matrix retain one authoritative selection across lazy renders."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dashboard import selection
from dashboard.state import key


class SharedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.scope = SimpleNamespace(steps=[(0, 0), (1, 0), (2, 0)], by_node={'topic': [], 'child': []})
        self.plane = dict(payload_id='revision', series={name: {'n': [1, 1, 1]} for name in ('topic', 'child')})
        self.matrix = dict(payload_id='revision', series={})
        self.state = {}

    def test_plane_matrix_rerender_plane_preserves_path_and_time(self):
        event = dict(payload_id='revision', selected='child', path=['topic'], t=0)
        with patch.dict('sys.modules', streamlit=SimpleNamespace(session_state=self.state)):
            self.assertEqual(selection.shared(event, self.plane, self.scope), ('child', 0, 'topic'))
            self.assertEqual(selection.shared({}, self.matrix, self.scope), ('child', 0, 'topic'))
            request = dict(payload_id='revision', step=1, seq='matrix-1')
            self.assertEqual(selection.shared({}, self.matrix, self.scope, request), ('child', 1, 'topic'))
            self.assertEqual(selection.shared({}, self.matrix, self.scope, request), ('child', 1, 'topic'))
            self.assertEqual(selection.shared(event, self.plane, self.scope, request), ('child', 1, 'topic'))

    def test_invalid_and_late_events_do_not_reset_authoritative_selection(self):
        event = dict(payload_id='revision', selected='child', path=['topic'], t=0)
        with patch.dict('sys.modules', streamlit=SimpleNamespace(session_state=self.state)):
            selection.shared(event, self.plane, self.scope)
            for bad in ({}, None, dict(event, payload_id='old'), dict(event, selected='old-node'),
                        dict(event, path='topic'), dict(event, path=['old-node']),
                        *[dict(event, t=value) for value in ('invalid', 1.5, True, -1, 10)]):
                self.assertEqual(selection.shared(bad, self.matrix, self.scope), ('child', 0, 'topic'))
            for value in ('invalid', 1.5, True, -1, 10):
                request = dict(payload_id='revision', step=value, seq='bad')
                self.assertEqual(selection.shared({}, self.matrix, self.scope, request), ('child', 0, 'topic'))

    def test_new_payload_resets_selection_and_request_sequence_is_scoped(self):
        event = dict(payload_id='revision', selected='child', path=['topic'], t=0)
        with patch.dict('sys.modules', streamlit=SimpleNamespace(session_state=self.state)):
            selection.shared(event, self.plane, self.scope, dict(payload_id='revision', step=1, seq='one'))
            new = dict(self.matrix, payload_id='new-revision')
            request = dict(payload_id='new-revision', step=0, seq='one')
            self.assertEqual(selection.shared(event, new, self.scope, request), (None, 0, None))
            self.assertEqual(self.state[key('selection')]['id'], 'new-revision')


if __name__ == '__main__':
    unittest.main()

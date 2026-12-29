"""Reader markup uses typed agents for counts and observations for navigation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dashboard.emergence import strategy
from dashboard.views import evidence


class EvidenceNavigation(unittest.TestCase):
    def setUp(self):
        self.decision = dict(options=[('yes', 'Yes <choice>')])
        self.paths = []
        for i in range(9):
            stages = [['Profile'], ['Profile'], ['Pathway']]
            if i in (6, 7):
                stages = [['Pathway'], ['Profile', 'Network'], ['Profile']]
            if i == 8:
                stages[1] = []
            steps = [dict(stage=stage, source='recorded', family=family, text='detail <script>', why='')
                     for stage, tags in zip(strategy.RECORDED_STAGES, stages) for family in tags]
            self.paths.append(dict(id=f'answer-{i}', agent='shared' if i in (6, 7) else i,
                                   steps=steps, rests_on='Profile', action='yes', action_label='Yes <choice>',
                                   answer=f'Response {i}', story='Story & evidence'))
        self.inputs = SimpleNamespace(answers={p['id']: dict(space='s') for p in self.paths},
                                      options={'s': self.decision['options']})

    def groups(self):
        return strategy.groups(self.inputs, self.inputs.answers, paths=self.paths)

    def test_agent_count_is_independent_of_answers_and_stages(self):
        markup = evidence._flagged_agents(self.groups(), self.decision)
        self.assertIn('Flagged agents <span>(1)', markup)
        self.assertEqual(markup.count('data-answer="answer-6"'), 3)
        self.assertEqual(markup.count('data-answer="answer-7"'), 3)
        self.assertEqual(markup.count('Show 2 in flow'), 3)
        self.assertIn('6 of 8', markup)
        self.assertIn('Network + Profile', markup)
        self.assertIn('<th scope="col">Outcome</th>', markup)
        self.assertIn('Yes &lt;choice&gt;', markup)

    def test_same_display_name_distinct_typed_agents(self):
        self.paths[6]['agent'], self.paths[7]['agent'] = '0', 0
        markup = evidence._flagged_agents(self.groups(), self.decision)
        self.assertIn('Flagged agents <span>(2)', markup)
        self.assertIn('0 [str]', markup)
        self.assertIn('0 [int]', markup)

    def test_reveal_is_separate_from_current_filter_and_script(self):
        with patch.object(evidence.st, 'html') as render:
            evidence._reader(self.groups(), self.decision, {}, None, self.inputs, {}, ['answer-6'],
                             self.paths, (), None, scope='scope "<&')
        records, script = render.call_args_list
        markup = records.args[0]
        self.assertIn('class="ep-path" data-observation-id="answer-6"', markup)
        self.assertIn('class="ep-outside" hidden data-observation-id="answer-7"', markup)
        self.assertNotIn('data-observation-id="answer-1"', markup)
        self.assertIn('Response 7', markup)
        self.assertIn('Story &amp; evidence', markup)
        self.assertNotIn('<script>', markup)
        self.assertFalse(records.kwargs.get('unsafe_allow_javascript'))
        self.assertTrue(script.kwargs['unsafe_allow_javascript'])
        self.assertNotIn('Response 7', script.args[0])

    def test_comparison_handles_empty_tied_and_cutoff_sensitive_cells(self):
        a, b = frozenset(['Profile']), frozenset(['Network'])
        for patterns, expected in [([], 'No classifiable answers'), ([a], 'Fewer than 5'),
                                   ([a] * 6, 'Fully convergent'), ([a, b] * 3, '2 patterns tied'),
                                   ([a] * 3 + [b] * 2, 'At 70% · mixed')]:
            with self.subTest(expected=expected):
                self.assertIn(expected, evidence._comparison_cell(strategy.assess(patterns)))

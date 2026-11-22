import sqlite3
import unittest
from unittest.mock import patch
from odin_nba import learning as L
from odin_nba.gates import load_gates, market_gate


class HistoryFitTests(unittest.TestCase):
    def setUp(self):
        self.con = L.connect(':memory:')

    def add(self, event, market=.5, model=.9, outcome=1.):
        self.con.execute('INSERT INTO settled VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                         (event,'total','2026-01-01T00:00:00Z',220.,market,model,model,outcome,5.,225.,'2026-01-02'))
        self.con.commit()

    def test_no_history_uses_existing_blend(self):
        self.assertEqual(L.fit_market_weights(self.con,'total')['weights']['model'],.5)

    def test_one_game_does_not_apply_a_sample_hold(self):
        self.add('one')
        fit = L.fit_market_weights(self.con,'total')
        self.assertEqual(fit['n_settled'],1)
        self.assertEqual(fit['weights']['model'],.5)

    def test_two_games_can_produce_a_fitted_weight(self):
        self.add('one'); self.add('two')
        fit = L.fit_market_weights(self.con,'total')
        self.assertGreater(fit['weights']['model'],0)
        self.assertGreater(fit['walk_forward_gain'],0)

    def test_losing_candidate_uses_measured_market_baseline(self):
        self.add('one',outcome=0.); self.add('two',outcome=0.)
        self.assertEqual(L.fit_market_weights(self.con,'total')['weights']['model'],0.)

    def test_missing_weights_file_does_not_create_a_hold(self):
        self.assertEqual(load_gates(None)['markets'],{})
        self.assertEqual(market_gate(load_gates(None),'spread')['weights'],None)

    def test_history_evidence_is_recorded_without_withholding(self):
        spread={'weights':{'model':.3,'network':0.,'market':.7},'final_logloss':.6,'market_logloss':.7}
        evidence={'history':{'spread':{'roi':-.1}}}
        with patch('odin_nba.learning.spread_walk_forward',return_value=spread):
            result=L.build_gates({},self.con,1,history_evidence=evidence)
        self.assertEqual(result['history_evidence'],evidence)
        self.assertEqual(result['markets']['spread']['weights']['model'],.3)

    def test_worse_out_of_sample_spread_keeps_market_baseline(self):
        spread={'weights':{'model':.3,'network':0.,'market':.7},'final_logloss':.8,'market_logloss':.7}
        with patch('odin_nba.learning.spread_walk_forward',return_value=spread):
            result=L.build_gates({},self.con,1)
        self.assertEqual(result['markets']['spread']['weights']['model'],0.)

    def test_missing_out_of_sample_score_keeps_existing_blend(self):
        spread={'weights':{'model':0.,'network':0.,'market':1.},'final_logloss':None,'market_logloss':None}
        with patch('odin_nba.learning.spread_walk_forward',return_value=spread):
            result=L.build_gates({},self.con,1)
        self.assertEqual(result['markets']['spread']['weights']['model'],.5)

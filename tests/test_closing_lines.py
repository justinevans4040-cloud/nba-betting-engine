import unittest
from unittest.mock import patch
from odin_nba import learning as L
from odin_nba.closing_lines import parse_close, refresh_closes


class ClosingLinesTests(unittest.TestCase):
    def test_parser_uses_explicit_close_values(self):
        item={'provider':{'name':'Book','priority':1},
              'homeTeamOdds':{'close':{'pointSpread':{'american':'-3.5'},'spread':{'american':'-110'},'moneyLine':{'american':'-150'}}},
              'awayTeamOdds':{'close':{'spread':{'american':'-110'},'moneyLine':{'american':'+130'}}},
              'close':{'total':{'american':'220.5'},'over':{'american':'-108'},'under':{'american':'-112'}}}
        close=parse_close({'items':[item]})
        self.assertEqual((close['home_line'],close['home_ml'],close['total_line']),(-3.5,-150.,220.5))

    def test_no_explicit_close_is_not_filled_from_current(self):
        self.assertIsNone(parse_close({'items':[{'provider':{'name':'Book'},'spread':-3.5,'overUnder':220.5}]}))

    def test_live_provider_is_not_treated_as_close(self):
        self.assertIsNone(parse_close({'items':[{'provider':{'name':'Live'},'close':{'total':{'american':'220.5'}}}]}))

    def test_changed_closing_line_records_points_without_inventing_price_clv(self):
        con=L.connect(':memory:')
        con.execute("INSERT INTO predictions(event_id,market,cycle_at,commence_time,side,line,odds,win_prob,market_prob,graded,result,profit) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    ('1','total','2026-11-01T00:00:00Z','2026-11-02T00:00:00Z','OVER',220.5,-110,.55,.5,1,'W',100/110))
        close={'provider':'Book','home_line':-3.5,'home_spread':-110,'away_spread':-110,
               'home_ml':-150,'away_ml':130,'total_line':222.5,'over':-110,'under':-110}
        with patch('odin_nba.closing_lines.fetch_close',return_value=close):
            self.assertEqual(refresh_closes(con,{'1':{'home_score':115,'away_score':110}}),1)
        row=con.execute('SELECT close_line,clv,clv_points,close_source FROM predictions').fetchone()
        self.assertEqual(row,(222.5,None,2.,'ESPN Book'))

"""Read explicitly identified closing prices for settled NBA games."""
import json
import urllib.request

URL = 'https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds?limit=50'


def number(value):
    if value in (None, ''):
        return None
    text = str(value).strip().upper()
    if text in ('PK','PICK'):
        return 0.0
    if text in ('EV','EVEN'):
        return 100.0
    try:
        return float(text)
    except ValueError:
        return None


def parse_close(payload):
    items = sorted(payload.get('items') or [], key=lambda item:(item.get('provider') or {}).get('priority',999))
    for item in items:
        provider = (item.get('provider') or {}).get('name') or ''
        if 'live' in provider.lower():
            continue
        home = ((item.get('homeTeamOdds') or {}).get('close') or {})
        away = ((item.get('awayTeamOdds') or {}).get('close') or {})
        total = item.get('close') or {}
        def val(obj, key):
            return number((obj.get(key) or {}).get('american'))
        result = {'provider':provider,'home_line':val(home,'pointSpread'),
                  'home_spread':val(home,'spread'),'away_spread':val(away,'spread'),
                  'home_ml':val(home,'moneyLine'),'away_ml':val(away,'moneyLine'),
                  'total_line':val(total,'total'),'over':val(total,'over'),'under':val(total,'under')}
        if any(result[k] is not None for k in ('home_line','home_ml','away_ml','total_line')):
            return result
    return None


def fetch_close(event_id):
    request = urllib.request.Request(URL.format(id=event_id),headers={'User-Agent':'Mozilla/5.0 ODIN-LineForge'})
    with urllib.request.urlopen(request,timeout=15) as response:
        return parse_close(json.load(response))


def refresh_closes(con, finals):
    from .learning import _dec
    pending = con.execute('SELECT DISTINCT event_id FROM predictions WHERE graded=1 AND close_source IS NULL').fetchall()
    updated = 0
    for (event_id,) in pending:
        if str(event_id) not in finals:
            continue
        try:
            close = fetch_close(event_id)
        except (OSError,ValueError):
            continue
        if not close:
            continue
        for market,side,line,odds,cycle_at in con.execute('SELECT market,side,line,odds,cycle_at FROM predictions WHERE event_id=? AND graded=1 AND close_source IS NULL',(event_id,)).fetchall():
            first = side in ('HOME','OVER')
            if market == 'spread':
                close_line=close['home_line']; a,b=(close['home_spread'],close['away_spread']) if first else (close['away_spread'],close['home_spread'])
                points=(float(line)-close_line)*(1 if first else -1) if close_line is not None else None
            elif market == 'total':
                close_line=close['total_line']; a,b=(close['over'],close['under']) if first else (close['under'],close['over'])
                points=(close_line-float(line))*(1 if first else -1) if close_line is not None else None
            else:
                close_line=None; points=None
                a,b=(close['home_ml'],close['away_ml']) if first else (close['away_ml'],close['home_ml'])
            probability = clv = None
            if a not in (None,0) and b not in (None,0):
                ia,ib=1/_dec(a),1/_dec(b); probability=ia/(ia+ib)
                if market=='moneyline' or close_line==line:
                    clv=_dec(odds)*probability-1
            if probability is not None or close_line is not None:
                source = 'ESPN '+close['provider'] if probability is not None and (market=='moneyline' or close_line is not None) else None
                con.execute('''UPDATE predictions SET close_line=?,close_prob=?,clv=?,clv_points=?,close_source=?
                    WHERE event_id=? AND market=? AND cycle_at=?''',
                    (close_line,probability,clv,points,source,event_id,market,cycle_at))
                updated += 1
    con.commit()
    return updated

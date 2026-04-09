import sys, traceback
sys.path.insert(0,'.')
import logging
logging.disable(logging.CRITICAL)
from backtest import SyntheticDataAdapter, BacktestEngine
adapter = SyntheticDataAdapter(n_stocks=10, seed=42)
engine = BacktestEngine(adapter)
try:
    nav_df, trade_df = engine.run('2022-01-01', '2022-03-31')
    print('OK:', len(nav_df), 'nav rows,', len(trade_df), 'trades')
except Exception:
    tb = traceback.format_exc()
    with open('debug_traceback.txt', 'w') as f:
        f.write(tb)
    print(tb)

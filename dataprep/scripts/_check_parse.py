import sqlite3
conn = sqlite3.connect('/Users/s748779/local_vs/dataprep/tables/anzsic.db')
rows = conn.execute('SELECT code, text FROM descriptions').fetchall()
has_excl  = sum(1 for _, t in rows if 'Exclusions' in t)
has_prim  = sum(1 for _, t in rows if 'Primary Activities' in t)
only_excl = sum(1 for _, t in rows if 'Exclusions' in t and 'Primary Activities' not in t)
only_prim = sum(1 for _, t in rows if 'Primary Activities' in t and 'Exclusions' not in t)
neither   = sum(1 for _, t in rows if 'Exclusions' not in t and 'Primary Activities' not in t)
print(f'Total              : {len(rows)}')
print(f'Has Exclusions     : {has_excl}')
print(f'Has Primary Acts   : {has_prim}')
print(f'Only Exclusions    : {only_excl}')
print(f'Only Primary Acts  : {only_prim}')
print(f'Neither            : {neither}')
for code, t in rows:
    if 'Exclusions' not in t and 'Primary Activities' not in t:
        print(f'  NEITHER [{code}]: {repr(t[:300])}')
        break

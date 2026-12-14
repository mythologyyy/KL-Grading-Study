if __name__ == '__main__':
    from pathlib import Path
    import pandas as pd
    import sys
    from core.config import DATA_ROOT as out
    d = pd.concat([pd.read_csv(out / f, dtype={'setting': str}) for f in ['sensitivity.csv', 'intact.csv']])
    assert len(d) == 90 and (not d.duplicated(['setting', 'mode', 'seed']).any())
    assert (d.groupby(['setting', 'mode']).size() == 5).all()
    print(d.groupby(['setting', 'mode'])[['acc', 'auc', 'r0', 'r1', 'r2', 'r3', 'r4']].agg(['mean', 'std']).round(4).to_string())

    def get(k, mode):
        return d[(d.setting == k) & (d['mode'] == mode)].set_index('seed')[['acc', 'r0', 'r1', 'r2']]
    for a, b in [(('0.15', 'gate'), ('rand', 'gate')), (('0.15', 'gate'), ('0.15', 'concat')), (('rand', 'gate'), ('0.15', 'image')), (('intact', 'gate'), ('0.15', 'image'))]:
        print(a, b, (get(*a) - get(*b)).agg(['mean', 'std']).round(3).to_string())

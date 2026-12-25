"""Generate manuscript graphics and the threshold table from the archived results."""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent
R = P.parent/'results'
t = pd.read_csv(R/'summary.csv')
seed = pd.read_csv(P.parent/'research/seed_majority.csv')
with (P/'thresholds.tex').open('w') as f:
    for x,y in zip(t.itertuples(),seed.itertuples(),strict=True):
        assert x.pp == y.threshold_pp
        print(f'{x.pp} & {y.source_j1}/{y.source_j2} & {y.judge_adv}/{y.judge_harm} & '
              f'{100*x.contrast:.1f} & {y.majority_flip_j1}/{y.majority_flip_j2} & '
              f'{100*x.majority_contrast:.1f} & {x.review}'+r' \\',file=f)
with (P/'intervals.tex').open('w') as f:
    d = pd.read_csv(R/'uncertainty.csv').query("metric=='contrast'").set_index('design')
    print(r'\begin{tikzpicture}[x=0.195cm,y=0.62cm,font=\small\sffamily]',file=f)
    for k in range(0,46,10):
        print(rf'\draw[black!14] ({k},-.4) -- ({k},3.4); \node[below] at ({k},-.4) {{{k}}};',file=f)
    print(r'\draw[rust,thick,dashed] (19.1667,-.4)--(19.1667,3.4);',file=f)
    for i,(k,label) in enumerate([('equal_size','Equal item counts'),('items_only','Items only'),
                                   ('fixed_items','Families and corpora'),('crossed','All three axes')]):
        lo,mid,hi = d.loc[k,['lo','median','hi']]*100
        print(rf'\node[left] at (-1,{i}) {{{label}}}; \draw[teal,line width=1.5pt] ({lo},{i})--({hi},{i});'
              rf'\fill[teal] ({mid},{i}) circle (2.6pt); \node[right] at (43,{i}) {{{lo:.1f}--{hi:.1f}}};',file=f)
    print(r'\end{tikzpicture}',file=f)
with (P/'budget.tex').open('w') as f:
    d = pd.read_csv(R/'screen.csv')
    for n in [8,32,76,144]:
        g = d[d.test==f'budget_{n}'].set_index('method')
        x = g.loc['D_minus_behavior']
        print(f"{n} & {g.loc['D','mean']:.3f} & {g.loc['behavior','mean']:.3f} & "
              f"{x['mean']:+.3f} & [{x.lo:+.3f}, {x.hi:+.3f}]"+r' \\',file=f)

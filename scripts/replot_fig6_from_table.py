"""Redraw Fig. 6 from the raw configuration table written by analyse_revision.py (labels: "vs full model")."""
import re, matplotlib
matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8.5,"axes.linewidth":0.6})
rows=[]
for L in open('../paper/generated/tab_configs_raw.tex'):
    if '&' not in L or L.startswith(('Proposed','Full model','\\multicolumn')): continue
    c=[x.strip() for x in L.rstrip('\\\n ').split('&')]
    def d(cell):
        m=re.match(r"([+-]?\d\.\d\d) \((-?\d\.\d\d)--(-?\d\.\d\d)\)",cell)
        g=m.groups(); return (float(g[0]),float(g[1]),float(g[2]),not g[1].startswith('-'),g[2].startswith('-'))
    rows.append((c[0],d(c[5]),d(c[7])))
fig,axs=plt.subplots(1,2,figsize=(7.2,6.2),sharey=True)
y=list(range(len(rows)))[::-1]
for ax,j,t in zip(axs,(1,2),("Walch","BIDSleep")):
    for yi,r in zip(y,rows):
        m,lo,hi,pos,neg=r[j]; col="#2a6f97" if pos else ("#c8553d" if neg else "#8d99ae")
        ax.plot([lo,hi],[yi,yi],color=col,lw=1.6); ax.plot(m,yi,'o',color=col,ms=3.5)
    ax.axvline(0,color='#333',lw=0.7); ax.set_title(f"{t}: $\\Delta\\kappa$ vs full model",fontsize=8.5)
    ax.set_xlabel("$\\Delta\\kappa$ (95 % participant-bootstrap CI)")
    for s in ["top","right"]: ax.spines[s].set_visible(False)
axs[0].set_yticks(y,[r[0] for r in rows])
fig.tight_layout(); fig.savefig('../paper/figures/fig6_configs.pdf',bbox_inches='tight')
print(len(rows))

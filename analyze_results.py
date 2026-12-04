"""Generate figures and paired statistics from saved experiment CSVs."""
from pathlib import Path
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
labels = ['BC','TD3+BC','Shared-lambda TD3+BC','Independent-lambda TD3+BC']
short = ['BC','Baseline TD3+BC','Shared lambda','Independent lambda']
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, default=ROOT/'evaluation_results_final.csv')
args = parser.parse_args()
d = pd.read_csv(args.input)
w = d.pivot(index='seed', columns='algorithm', values='return')[labels]
assert len(w)==100 and not w.isna().any().any()
summary = pd.DataFrame({'mean':w.mean(),'std_population':w.std(ddof=0),'min':w.min(),'max':w.max(),'episodes':w.count(),'completion_pct':d.groupby('algorithm').completed_1000_steps.mean()*100}).reindex(labels)
summary.to_csv(OUT/'summary.csv')
rows=[]
for a,b in combinations(labels,2):
 x=w[b]-w[a]; se=stats.sem(x); lo,hi=stats.t.interval(.95,len(x)-1,loc=x.mean(),scale=se); t,p=stats.ttest_rel(w[b],w[a]); rows.append([a,b,x.mean(),lo,hi,t,p,int((x>0).sum())])
pd.DataFrame(rows,columns=['baseline','candidate','mean_difference','ci95_low','ci95_high','t','p_unadjusted','wins']).to_csv(OUT/'paired_statistics.csv',index=False)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(name):
 plt.tight_layout(); plt.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight'); plt.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); plt.close()
plt.figure(figsize=(8,4.8)); bars=plt.bar(short,summary['mean'],yerr=summary.std_population,capsize=5); plt.bar_label(bars,fmt='%.2f',padding=5); plt.ylim(0,1100); plt.ylabel('Mean episodic return (± 1 SD)'); plt.title('Final evaluation: 100 matched seeds per model'); plt.xticks(rotation=12); save('performance_comparison')
plt.figure(figsize=(8,4.8)); plt.boxplot([w[a] for a in labels], tick_labels=short); plt.ylabel('Episodic return'); plt.title('Distribution of final evaluation returns'); plt.xticks(rotation=12); save('return_distribution')
files=['td3bc_training_history.csv','td3bc_shared_training_history.csv','td3bc_independent_training_history.csv']; stability=[]
plt.figure(figsize=(8,4.8))
for f,label in zip(files,short[1:]):
 h=pd.read_csv(ROOT/f); plt.plot(h.step,h.mean_return,marker='o',markersize=3,label=label); perfect=h[h.mean_return==1000]; stability.append([label,len(h),len(perfect),perfect.step.min(),h.mean_return.iloc[-1]])
plt.xlabel('Training updates'); plt.ylabel('Mean episodic return'); plt.title('Learning curves (10 evaluation episodes per checkpoint)'); plt.legend(); plt.ylim(0,1050); save('learning_curves')
pd.DataFrame(stability,columns=['algorithm','checkpoints','perfect_checkpoints','first_perfect_step','final_training_return']).to_csv(OUT/'training_stability.csv',index=False)
plt.figure(figsize=(8,4.8))
for f,label in zip(files,short[1:]):
 h=pd.read_csv(ROOT/f); plt.plot(h.step,h['lambda'],label=label)
plt.xlabel('Training updates'); plt.ylabel('Adaptive lambda'); plt.yscale('log'); plt.title('Adaptive Q-term coefficient during training'); plt.legend(); save('lambda_curves')
print(summary.to_string()); print(pd.read_csv(OUT/'paired_statistics.csv').to_string(index=False)); print(pd.read_csv(OUT/'training_stability.csv').to_string(index=False))

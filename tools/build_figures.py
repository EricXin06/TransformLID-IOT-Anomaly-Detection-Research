from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1]
out = root / 'figures'
out.mkdir(exist_ok=True)
def read(n): return pd.read_csv(root/'results'/n)
def save(fig,n):
    fig.savefig(out/(n+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(out/(n+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.labelcolor':'#263746','text.color':'#263746','axes.edgecolor':'#aab5bf','xtick.color':'#263746','ytick.color':'#263746','svg.fonttype':'none'})
colors=['#23678e','#d18a25','#7b639d','#458879']
devices=['Danmini','Ecobee']; seeds=[760,761,762]
base = read('table_02_baseline_metrics.csv')
s = read('table_03_training_seed_metrics.csv')
a = read('table_04b_attack_type_overlap.csv')
st = read('table_06_feature_stability.csv')
agg = read('table_03b_training_seed_summary.csv')
ens = read('table_04_embedding_ensembles.csv')
# 1: pipeline diagram; fixed conceptual workflow, not a claim about the unfinished holdout.
fig,ax=plt.subplots(figsize=(11,4.2));ax.set_xlim(0,11);ax.set_ylim(0,4.2);ax.axis('off')
def node(x,y,w,h,text,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.12',facecolor=c,edgecolor='none'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',color='white',fontsize=10,weight='medium')
def arrow(x,y,X,Y): ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#677684','lw':1.7})
node(.2,1.65,1.6,.85,'N-BaIoT\n115 features',colors[0]);node(2.1,1.65,1.8,.85,'Fixed partitions\nTrain-only scaling',colors[0]);arrow(1.8,2.07,2.1,2.07)
node(4.35,2.85,2.0,.75,'Original features\nIF / KNN / LID',colors[3]);node(4.35,.55,2.0,.75,'Benign-trained\ntransformer encoder',colors[3]);arrow(3.9,2.18,4.35,3.2);arrow(3.9,1.95,4.35,.95)
node(6.75,.55,1.7,.75,'Embedding\nKNN / LID',colors[2]);arrow(6.35,.93,6.75,.93);node(6.75,2.85,1.7,.75,'Anomaly\nscores',colors[2]);arrow(6.35,3.22,6.75,3.22)
node(8.9,1.65,1.9,.85,'Benign calibration\n& test evaluation',colors[1]);arrow(8.45,3.22,8.9,2.25);arrow(8.45,.93,8.9,1.9);ax.text(9.85,1.12,'Recall, FPR, overlap,\nfeature sensitivity',ha='center',va='top',fontsize=10);ax.set_title('Research pipeline: baseline and Euclidean embedding experiments',loc='left',pad=9);save(fig,'figure_01_pipeline')
# 2: baseline two panels with common model labels
models=['IsolationForest','KNN_distance','LID_original_features','TransformLID']; labels=['Isolation Forest','Original KNN','Original LID','TransformLID'];x=np.arange(4);fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for i,dev in enumerate(devices):
    b=base[base.device==dev].set_index('model').loc[models]
    for ax,col in zip(axs,['recall','test_fpr']):
        vals=b[col].to_numpy()*100; bars=ax.bar(x+(i-.5)*.35,vals,.35,label=dev,color=colors[i]);ax.bar_label(bars,labels=[f'{v:.1f}' if col=='recall' else f'{v:.2f}' for v in vals],padding=2,fontsize=8)
for ax,title,ylim in zip(axs,['Attack recall (%)','Benign false-positive rate (%)'],[(0,115),(0,1.2)]):ax.set_xticks(x,labels,rotation=23,ha='right');ax.set_title(title,loc='left');ax.set_ylim(*ylim);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axs[0].legend(frameon=False,loc='upper right');save(fig,'figure_02_baseline_performance')
# 3: seed recalls by device
fig,axs=plt.subplots(1,2,figsize=(9.5,4),sharey=True,layout='constrained')
for ax,dev in zip(axs,devices):
    for i,method in enumerate(['Embedding KNN','Embedding LID']):
        g=s[(s.device==dev)&(s.method==method)].sort_values('seed');ax.plot(g.seed.astype(str),g.recall_pct,marker='o',lw=2,color=colors[i],label=method)
    ax.set_title(dev,loc='left');ax.set_xlabel('Transformer training seed');ax.set_ylim(-5,105);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Attack recall (%)');axs[0].legend(frameon=False,loc='upper left');save(fig,'figure_03_training_seed_recall')
# 4: 12 rows, 10 categories
attack=a[a.attack_type!='benign'].copy();cats=sorted(attack.attack_type.unique());mat=[];rl=[]
for dev in devices:
    for method,key in [('KNN','knn_flagged'),('LID','lid_flagged')]:
        for seed in seeds:
            g=attack[(attack.device==dev)&(attack.seed==seed)].set_index('attack_type').loc[cats];mat.append(100*g[key].to_numpy()/g.records.to_numpy());rl.append(f'{dev} {method} {seed}')
fig,ax=plt.subplots(figsize=(10,6.5),layout='constrained');im=ax.imshow(mat,vmin=0,vmax=100,cmap='Blues',aspect='auto');ax.set_yticks(range(len(rl)),rl);ax.set_xticks(range(len(cats)),[c.replace('_attacks/',' / ') for c in cats],rotation=40,ha='right');ax.set_title('Attack-specific recall: embedding methods (%)',loc='left');
for i,row in enumerate(mat):
    for j,v in enumerate(row):ax.text(j,i,f'{v:.0f}' if v in [0,100] else f'{v:.1f}',ha='center',va='center',color='white' if v>60 else '#263746',fontsize=8)
fig.colorbar(im,ax=ax,label='Recall (%)',shrink=.8);save(fig,'figure_04_attack_type_heatmap')
# 5: ecobee false alarm count and baseline
fig,ax=plt.subplots(figsize=(7.2,4.1),layout='constrained');g=s[(s.device=='Ecobee')&(s.method=='Embedding KNN')].sort_values('seed');bars=ax.bar(g.seed.astype(str),g.false_alarms,color=colors[0],width=.55);ax.bar_label(bars,padding=4,labels=[f'{n} ({p:.2f}%)' for n,p in zip(g.false_alarms,g.test_false_alarm_pct)]);ax.axhline(7,color=colors[1],ls='--',lw=2,label='Original KNN: 7 false alarms');ax.set_ylim(0,70);ax.set_ylabel('False alarms among 999 benign records');ax.set_xlabel('Transformer training seed');ax.set_title('Ecobee embedding KNN: false alarms vary by seed',loc='left');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);save(fig,'figure_05_ecobee_false_alarms')
# 6: cross-seed explanation stability
fig,ax=plt.subplots(figsize=(7.6,4.2),layout='constrained');x=np.arange(3)
for i,(src,g) in enumerate(st.groupby('source_row')):
    g=g.sort_values(['seed_a','seed_b']);bars=ax.bar(x+(i-.5)*.34,g.top3_jaccard,.34,color=colors[i],label=f'Benign record {src}');ax.bar_label(bars,fmt='%.1f',padding=8,fontsize=9)
ax.axhline(st.top3_jaccard.mean(),ls='--',color='#626b74',label=f'Mean = {st.top3_jaccard.mean():.3f}');ax.set_xticks(x,['760 vs 761','760 vs 762','761 vs 762']);ax.set_ylim(0,1.17);ax.set_ylabel('Top-three feature Jaccard similarity');ax.set_xlabel('Training seed pair');ax.set_title('Exploratory feature sensitivity: cross-seed stability',loc='left');ax.legend(frameon=False,loc='upper left');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);save(fig,'figure_06_feature_stability')
print(agg.to_string(index=False));print(ens.to_string(index=False));print('Generated',len(list(out.glob('*.png'))),'figures')

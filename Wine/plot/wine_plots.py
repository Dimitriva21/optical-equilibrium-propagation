"""Wine tables (S4, S5) and Figures S3-S4 from the numerical runs.

Mean and SD over 20 runs; SD is the population SD (ddof=0).
"""
from pathlib import Path
import argparse
import math

import numpy as np
import pandas as pd
import matplotlib
if __name__=='__main__':matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parents[1]
RANKS=[1,2,3,4,6,8,12,20,32,64]
BITS=[2,3,4,6,8,12]
COLORS={'binary':'#1f77b4','continuous':'#d62728'}


def style():
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif',
        'font.size':11,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,
        'axes.linewidth':.8,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42})


def load(base=HERE):
    base=Path(base)
    return pd.read_csv(base/'data/runs.csv' if (base/'data/runs.csv').exists() else base/'runs.csv')


def summarize(rows,keys):
    result=rows.groupby(keys,dropna=False).accuracy_percent.agg(
        mean_percent='mean',SD_percent=lambda v:v.std(ddof=0),runs='count',
        worst_percent='min',best_percent='max').reset_index()
    return result


def tables(base=HERE,output=None):
    rows=load(base)
    numerical=rows[rows.regime=='numerical']
    rank=summarize(numerical[(numerical.free==100)&numerical.bits.isna()],['mode','rank'])
    precision=summarize(numerical[numerical.bits.notna()],['mode','bits'])
    comparison=summarize(rows[(rows['rank']==20)&rows.bits.isna()],['regime','mode','epochs','free','nudge'])
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        for name,frame in [('rank',rank),('precision',precision),('comparison',comparison)]:
            frame.to_csv(output/(name+'_summary.csv'),index=False)
    return comparison,rank,precision


def save(fig,output,stem):
    for suffix in ['pdf','png']:fig.savefig(Path(output)/(stem+'.'+suffix),dpi=300)


def panel(ax,mode,kind,data,baseline,letter):
    color=COLORS[mode];x=data['rank'].to_numpy() if kind=='rank' else data.bits.to_numpy()
    for column,marker,linestyle,face,width in [
        ('best_percent','^','--','white',.8),
        ('worst_percent','v',':','white',.8),
        ('mean_percent','o','-',color,1.),
    ]:
        ax.plot(x,data[column],marker=marker,ls=linestyle,color=color,
            markerfacecolor=face,markersize=3,markeredgewidth=.6,linewidth=width,
            zorder=3 if column=='mean_percent' else 2)
    if kind=='rank':
        ax.set(xscale='log',xlim=(.82,80),xlabel=r'Patterns $K$')
        ax.set_xticks(RANKS,labels=list(map(str,RANKS)));ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.axhline(baseline,color='.45',ls='-.',lw=.8,zorder=1,label='Full precision')
        ax.set(xlim=(1.5,12.5),xlabel='Precision (bits)');ax.set_xticks(BITS)
        ax.legend(loc='lower right',fontsize=9,handlelength=1.6,handletextpad=.5,borderpad=.4,framealpha=.95,edgecolor='.8')
    ax.set(ylim=(0,104),yticks=[0,25,50,75,100],ylabel='Test accuracy (%)')
    ax.grid(color='#b8d8f4',ls='--',lw=.6,alpha=.8);ax.set_axisbelow(True);ax.tick_params(direction='in',width=.7)
    ax.text(-.18,1.035,letter,transform=ax.transAxes,fontsize=12.5,fontweight='bold',va='bottom')


def rank_precision(rank,precision,output):
    style();fig,axes=plt.subplots(2,2,figsize=(6.7,5.6),gridspec_kw={'width_ratios':[1.4,1]})
    fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.84,wspace=.38,hspace=.44)
    handles=[Line2D([],[],color='.15',marker=m,ls=ls,markersize=3,
        markeredgewidth=.6,markerfacecolor=face,linewidth=.8,label=label)
        for m,ls,face,label in [('^','--','white','Best of 20'),
                              ('o','-','.15','Mean'),('v',':','white','Worst of 20')]]
    fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,
        fontsize=10,columnspacing=1.5,handlelength=2,borderaxespad=.3)
    fig.legend(handles=[Line2D([],[],color=COLORS[mode],linewidth=1.1,
        label=f'{mode.capitalize()} patterns') for mode in COLORS],
        loc='upper center',bbox_to_anchor=(.5,.945),ncol=2,frameon=False,
        fontsize=10,columnspacing=1.5,handlelength=2,borderaxespad=.3)
    for i,mode in enumerate(['binary','continuous']):
        baseline=float(rank.loc[(rank['mode']==mode)&(rank['rank']==20),'mean_percent'].iloc[0])
        for j,kind in enumerate(['rank','precision']):
            source=rank if kind=='rank' else precision
            selected=source[source['mode']==mode].sort_values('rank' if kind=='rank' else 'bits')
            panel(axes[i,j],mode,kind,selected,baseline,['a)','b)','c)','d)'][2*i+j])
    save(fig,output,'Wine_rank_precision_best_mean_worst')
    return fig


def free_dynamics(base=HERE,output=None):
    """Figure S4: continue the last free phase of epoch 4 (40 inputs, 4-epoch 10/5 runs) with fixed parameters."""
    base=Path(base);path=base/'data/free_final_epoch4.npz' if (base/'data/free_final_epoch4.npz').exists() else base/'free_final_epoch4.npz'
    with np.load(path,allow_pickle=False) as z:
        state=z['initial_state'].astype(float).copy()
        coupling=z['modified_coupling'].astype(float);epsilon=float(z['epsilon']);alpha=float(z['alpha'])
    curves=[];trace=[];limit=math.pi/2
    for t in range(2001):
        encoded=np.clip(state,-limit,limit)
        field=np.einsum('nij,nj->ni',coupling,np.sin(encoded))
        force=np.cos(encoded[:,13:])*field[:,13:]-alpha*state[:,13:]
        proposed=np.clip(state[:,13:]+epsilon*force,-limit,limit)
        changes=np.max(np.abs(proposed-state[:,13:]),axis=1)
        curves.append(dict(step=t,delta_median=float(np.median(changes)),delta_max=float(changes.max())))
        trace.append(state[0,13:].copy())
        if t<2000:state[:,13:]=proposed
    curves=pd.DataFrame(curves);trace=np.array(trace)
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        curves.to_csv(output/'free_final_epoch4_curves.csv',index=False)
    style();fig,axes=plt.subplots(1,2,figsize=(5.2,2.75))
    fig.subplots_adjust(left=.125,right=.985,bottom=.20,top=.89,wspace=.50)
    blue,red=COLORS.values()
    for j in range(8):
        axes[0].plot(np.arange(151),trace[:151,j],lw=1.15,color=blue if j<3 else red,ls='-' if j<3 else '--',
            label='Output states' if j==0 else 'Hidden states' if j==3 else '_nolegend_')
    axes[0].set(xlabel='Free updates',ylabel='Neuron state (rad)',xlim=(0,150));axes[0].set_xticks([0,50,100,150])
    axes[0].legend(loc='center right',fontsize=9,handlelength=1.5,handletextpad=.5,borderpad=.3,labelspacing=.3,framealpha=.95,edgecolor='.8')
    for field,label,ls,color in [('delta_median','Median','-',blue),('delta_max','Maximum','--',red)]:
        axes[1].plot(curves.step,np.maximum(curves[field],1e-14),ls=ls,color=color,lw=1.4,label=label)
    axes[1].set(xscale='log',yscale='log',xlim=(1,2000),ylim=(5e-15,.4),xlabel='Free updates',ylabel=r'$\Delta_{\max}$ (rad)')
    axes[1].set_xticks([1,10,100,1000]);axes[1].set_yticks([1e-1,1e-5,1e-9,1e-13])
    axes[1].legend(loc='lower left',fontsize=9,handlelength=1.6,handletextpad=.5,borderpad=.3,labelspacing=.3,framealpha=.95,edgecolor='.8')
    for ax,letter in zip(axes,['a)','b)']):
        ax.axvline(10,color='.2',ls=':',lw=1);ax.tick_params(which='both',direction='in',width=.7,labelsize=9)
        ax.grid(which='major',color='#b8d8f4',ls='--',lw=.6,alpha=.8);ax.set_axisbelow(True)
        ax.text(-.28,1.035,letter,transform=ax.transAxes,fontsize=12.5,fontweight='bold',va='bottom')
    if output:save(fig,output,'Wine_free_epoch4_10_5')
    return fig,curves


def make_all(base=HERE,output=None):
    output=Path(output or HERE.parent/'outputs/Wine');output.mkdir(parents=True,exist_ok=True)
    comparison,rank,precision=tables(base,output)
    rows=load(base);selected=rows[rows.regime=='reconstruction']
    counts=np.rint(selected.accuracy_percent.to_numpy()*36/100).astype(int)
    correct,runs=np.unique(counts,return_counts=True)
    frequency=pd.DataFrame(dict(correct=correct,incorrect=36-correct,
                                accuracy_percent=100*correct/36,numerical_runs=runs))
    frequency.to_csv(output/'reconstruction_frequency.csv',index=False)
    first=rank_precision(rank,precision,output);second,curves=free_dynamics(base,output)
    return dict(comparison=comparison,rank=rank,precision=precision,frequency=frequency,
                figures=[first,second],free_curves=curves)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=HERE);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=make_all(args.data,args.output)
    print(result['comparison'].to_string(index=False));plt.close('all')

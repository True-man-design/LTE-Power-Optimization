"""Chapter 3 figures. Series names match the English CSV keys."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

colors = ['#4472C4','#ED7D31','#70AD47']
labels = ['No control','Threshold control','Predictive control']
modes = ['baseline','threshold','predictive']

def axes(x,y):
    f,a = plt.subplots(figsize=(10,5.5),layout='constrained')
    a.set(xlabel=x,ylabel=y)
    a.set_axisbelow(True)
    a.grid(axis='y',color='#D9D9D9')
    a.spines[['right','top']].set_visible(False)
    return a

def save(a,path,n):
    if a.get_legend_handles_labels()[0]:
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
    a.figure.savefig(path/f'fig_3_{n}.png',dpi=300)
    plt.close(a.figure)

def bars(path,n,values,ticks,x,y):
    a=axes(x,y)
    for j,(v,c,l) in enumerate(zip(values,colors,labels)):
        b=a.bar(np.arange(len(ticks))+(j-1)*.26,v,.25,color=c,label=l)
        a.bar_label(b,fmt='%g',padding=3,fontsize=9)
    a.margins(y=.14)
    a.set_xticks(range(len(ticks)),ticks)
    save(a,path,n)

def overview(r,t,scores,path):
    a=axes('Initial SOC (%)','LTE power (W)')
    x=np.arange(50,101,10)
    a.plot(x,48.64*(x-10)/24-10,'o-',label='Mean power limit')
    a.axhline(100,ls='--',color=colors[1],label='Minimum power')
    save(a,path,1)
    for n,s in enumerate([100,80,70],2):
        a=axes('Elapsed time (h)','Battery SOC (%)')
        for m,l,c in zip(modes,labels,colors):
            q=t[(t.initial_soc==s)&(t['mode']==m)]
            a.plot(np.r_[0,q.hour+1/12],np.r_[s,q.soc_end],color=c,label=l,ls='--' if m=='predictive' else '-')
        a.axhline(10,color='grey',ls=':')
        a.set(xlim=(0,24),ylim=(0,102),xticks=range(0,25,2))
        save(a,path,n)
    v=np.array([r[r['mode']==m].runtime_h for m in modes])
    for n,y,lab in [(5,v,'Operating time (h)'),(6,24-v,'Downtime (h)')]:
        bars(path,n,y.round(2),[100,80,70],'Initial SOC (%)',lab)
    a=axes('Error metric','Forecast error (W)')
    for i,row in scores.iterrows():
        b=a.bar(np.arange(2)+(i-.5)*.35,[row.MAE,row.RMSE],.34,label=f'{int(row.hours)} h',color=colors[i])
        a.bar_label(b,fmt='%.2f',padding=3)
    a.set_xticks([0,1],['MAE','RMSE'])
    save(a,path,15)
    f,aa=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    for i,row in scores.iterrows():
        aa[i].pie([row.R2,1-row.R2],colors=[colors[i],'#E7E6E6'],startangle=90,wedgeprops={'width':.28})
        aa[i].text(0,0,f'R² = {row.R2:.4f}',ha='center',fontsize=16)
        aa[i].set_title(f'{int(row.hours)} h horizon')
    save(aa[0],path,16)

def scenarios(r,path):
    groups=[r[r['mode']==m] for m in modes]
    bars(path,7,[g.groupby('outage_h').success.sum() for g in groups],range(4,25,4),'Outage (h)','Successful cases out of 8')
    for n,k,lab in [(8,'runtime_h','Operating time (h)'),(9,'served_pct','LTE demand served (%)')]:
        a=axes('Outage (h)',lab)
        a.set_title('Initial SOC 60%')
        for g,l,c in zip(groups,labels,colors):
            q=g[g.initial_soc==60]
            a.plot(q.outage_h,q[k],marker='o',color=c,label=l,ls='--' if c==colors[2] else '-')
        save(a,path,n)
    z=groups[2].pivot(index='initial_soc',columns='outage_h',values='served_pct')
    a=axes('Outage (h)','Initial SOC (%)')
    a.grid(False)
    im=a.imshow(z,origin='lower',aspect='auto',cmap='YlGn',vmin=0,vmax=100)
    a.set_xticks(range(6),z.columns)
    a.set_yticks(range(8),z.index)
    for (i,j),v in np.ndenumerate(z.values):
        a.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>65 else 'black')
    a.figure.colorbar(im,label='LTE demand served (%)')
    save(a,path,10)
    a=axes('Successful cases (%)','')
    b=a.barh(labels,[100*g.success.mean() for g in groups],color=colors)
    a.bar_label(b,fmt='%.2f%%',padding=6)
    a.set_xlim(0,100)
    a.invert_yaxis()
    save(a,path,17)

def sensitivity(r,path):
    for n,f,x,lab in [(11,'bias','bias','Forecast shift (%)'),(12,'bias','bias','Forecast shift (%)'),(13,'soh','soh','Battery SOH (%)'),(14,'duration','actual_h','Actual outage (h)')]:
        a=axes(lab,'LTE demand served (%)' if n==12 else 'Operating time (h)')
        for s,c in [(70,colors[0]),(80,colors[2])]:
            q=r[(r.factor==f)&(r.initial_soc==s)]
            a.plot(q[x],q.served_pct if n==12 else q.runtime_h,marker='o',color=c,label=f'Initial SOC {s}%')
        a.set_xticks(q[x])
        a.ticklabel_format(axis='y',useOffset=False)
        save(a,path,n)

from classic_weather import *
from classic_run import NAMES
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = ['#b95621','#006890']
L = ['БИНС → ОФК-2','БИНС + ГНСС → ОФК-1 → ОФК-2']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
def save(fig,key):
    fig.savefig(DOC/(key+'.png'),dpi=145,bbox_inches='tight')
    plt.close(fig)


def data(key,mode):
    name = f'classic_{key}' if mode=='base' else f'weather_{key}_{mode}'
    with np.load(OUT/(name+'.npz')) as d:
        return dict(d)


def interval(d):
    h = {40:2.02269,16:2.13145}[len(d)]*d.std(ddof=1)/np.sqrt(len(d))
    return [d.mean(),d.mean()-h,d.mean()+h]


def write(name,rows):
    with open(DOC/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)


def stats():
    summary = [['group','mode','n','INS_pct','dual_pct','gain_pct','wins','delta_pp','low95','high95','dual_vs_base_pp','low95','high95']]
    details = [['group','mode','channel','NIS','NEES','coverage_pct','max_abs_lag1','rmse_down','rmse_forward',*NAMES]]
    pairs = [['group','mode','seed','ins_pct','dual_pct']]
    for key,mode in [(g,'base') for g in ['wind','seq','adis','calm']]+RUNS:
        d = data(key,mode)
        e,p,v = d['err'][:,:,-1],d['p'][:,:,-1],d['v']
        ae = abs(e/target)*100
        scores = ae.mean(-1)
        a,b = scores.mean(0)
        diff = scores[:,0]-scores[:,1]
        old = abs(data(key,'base')['err'][:,1,-1]/target).mean(-1)*100
        summary.append([key,mode,len(e),a,b,100*(1-b/a),sum(diff>0),*interval(diff),*interval(old-scores[:,1])])
        pairs.extend([key,mode,c[1],*row] for c,row in zip(GROUPS[key],scores))
        for j in range(2):
            nis = (v[:,j]**2).sum(-1).mean()
            nees = (np.linalg.solve(np.linalg.cholesky(p[:,j]),e[:,j,:,None])**2).sum(1).mean()
            lag = max(abs(np.corrcoef(u[:,1:].ravel(),u[:,:-1].ravel())[0,1]) for u in v[:,j].transpose(2,0,1))
            coverage = 100*(abs(e[:,j])<=3*np.sqrt(np.diagonal(p[:,j],axis1=-1,axis2=-2))).mean()
            w = np.stack([wind_truth(c[0]) for c in GROUPS[key]])
            rmse = np.sqrt(((d['w'][:,j]-w)**2 if 'w' in d else w**2).mean((0,1)))
            details.append([key,mode,j,nis,nees,coverage,lag,*rmse,*ae[:,j].mean(0)])
        print(key,mode,np.round(summary[-1][3:10],3),np.round(details[-1][3:9],3))
    write('summary',summary)
    write('diagnostics',details)
    write('pairs',pairs)


def plots():
    d = data('wind','full')
    e,p = d['err'],d['p']
    fig,ax = plt.subplots(1,2,figsize=(12,4.4))
    for j in range(2):
        ax[0].plot(TIME,100*abs(e[:,j]/target).mean((0,2)),color=C[j],lw=2,label=L[j])
        ax[1].bar(np.arange(8)+(j-.5)*.37,100*abs(e[:,j,-1]/target).mean(0),width=.36,color=C[j])
    ax[0].axvspan(120,125,color='grey',alpha=.13)
    ax[0].set(xlabel='Время, с',ylabel='Средняя абсолютная относительная ошибка, %',title='Динамика ошибки восьми коэффициентов')
    ax[1].set_xticks(range(8),NAMES)
    ax[1].set(title='Ошибка на 170-й секунде, %')
    for a in ax:
        a.grid(axis='y',alpha=.25)
        a.set_ylim(bottom=0)
    fig.suptitle('FX1  /  Ветер, двойной импульс, 40 пар  /  Расширенная модель ошибок',weight='bold')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.08,1,.96))
    save(fig,'accuracy')
    fig,axs = plt.subplots(2,4,figsize=(14,6),sharex=True)
    for i,ax in enumerate(axs.flat):
        s = 300*np.sqrt(p[0,1,:,i,i])/abs(target[i])
        ax.fill_between(TIME,-s,s,color='#b5dbec',label='Расчётная полоса ±3σ')
        ax.plot(TIME,100*e[0,1,:,i]/abs(target[i]),color='#a13116',label='Ошибка оценки')
        ax.axhline(0,color='#344454',lw=.8)
        ax.grid(alpha=.2)
        ax.set_title(NAMES[i])
    fig.suptitle('Два контура   /   Ошибка в % от модуля эталона   /   FX1, ветер, первая реализация (6000)',weight='bold')
    fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.supxlabel('Время, с',y=.075,fontsize=11)
    fig.tight_layout(rect=(0,.10,1,.96))
    save(fig,'sigma')
    fig,axs = plt.subplots(2,2,figsize=(13,6),sharex=True)
    for j in range(2):
        w = wind_truth(GROUPS['wind'][j][0])
        for i in range(2):
            ax = axs[i,j]
            ax.plot(TIME,w[:,i],color='#212a39',label='Модель FX1',lw=1.2)
            ax.plot(TIME,d['w'][j,1,:,i],color='#ce5b28',label='Оценка двухконтурной схемы',lw=1.3)
            ax.grid(alpha=.2)
            ax.set_ylabel(['Вниз, м/с','Вдоль траектории, м/с'][i])
        axs[0,j].set_title(['Быстрые порывы, τ = 0,8 с','Медленные порывы, τ = 5 с'][j])
        axs[1,j].set_xlabel('Время, с')
    fig.suptitle('Эквивалентные компоненты ветра  /  Первые две реализации',weight='bold')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.95))
    save(fig,'wind')


if __name__=='__main__':
    stats()
    plots()

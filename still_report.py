from still_check import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        csv.writer(fp).writerows(rows)

def interval(a):
    s=2.02269*a.std(ddof=1)/np.sqrt(len(a))
    return [a.mean(),a.mean()-s,a.mean()+s]

def get(key):
    with np.load(OUT/f'still_{key}.npz') as f:
        return [f[k] for k in ['err','p','nis']]

def report():
    stats=[['case','channel','MAPE_pct','NEES','NIS','coverage3_pct',*NAMES]]
    ci=[['case','gain_pct','wins','delta_pp','low95','high95']]
    pairs=[['case','seed','channel','MAPE_pct']]
    for key in MODES:
        e,p,nis=get(key)
        e,p=e[:,:,-1],p[:,:,-1]
        ae=100*abs(e/target)
        score=ae.mean(2)
        for j in range(e.shape[1]):
            nees=(np.linalg.solve(np.linalg.cholesky(p[:,j]),e[:,j,:,None])**2).sum(1).mean()
            cover=100*(abs(e[:,j])<=3*np.sqrt(np.diagonal(p[:,j],axis1=-1,axis2=-2))).mean()
            stats.append([key,j,score[:,j].mean(),nees,nis[:,j].mean(),cover,*ae[:,j].mean(0)])
            pairs.extend([key,c[1],j,s] for c,s in zip(CASES,score[:,j]))
        if key!='clean':
            a,b=score.mean(0)
            delta=score[:,0]-score[:,1]
            ci.append([key,100*(1-b/a),sum(delta>0),*interval(delta)])
            print(key,np.round([a,b,*ci[-1][1:],*stats[-1][3:6]],3))
    write('summary',stats)
    write('intervals',ci)
    write('runs',pairs)
    clean=get('clean')[0]
    paired=get('paired')[0]
    fig,ax=plt.subplots(1,2,figsize=(13,4.7))
    colors=['#647787','#8b56ae','#bd5420','#006682']
    for i,(name,err) in enumerate(zip(['Линейная, точный вход','FX1, точный вход','FX1, БИНС','FX1, БИНС + ГНСС'],
                                     [clean[:,2],clean[:,3],paired[:,0],paired[:,1]])):
        a=100*abs(err/target).mean(0)
        ax[0].plot(TIME,a.mean(1),color=colors[i],label=name,lw=2)
        ax[1].bar(np.arange(8)+(i-1.5)*.2,a[-1],width=.19,color=colors[i])
    ax[0].set(xlabel='Время, с',ylabel='Средняя ошибка, %',title='Сходимость оценок',xlim=(117,170),yscale='log')
    ax[0].axvspan(120,125,color='grey',alpha=.13)
    ax[1].set_xticks(range(8),NAMES)
    ax[1].set(title='Ошибка на 170-й секунде',ylabel='Средняя абсолютная относительная ошибка, %')
    for a in ax:
        a.grid(axis='y',alpha=.22)
        a.spines[['right','top']].set_visible(False)
    fig.suptitle('Штиль  /  Точные положения приводов  /  40 пар  /  Шесть вспомогательных коэффициентов заданы с погрешностью',weight='bold')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.08,1,.96))
    fig.savefig(D/'results.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    report()

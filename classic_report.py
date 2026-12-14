from classic_fisher import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil

labels = dict(linear='Линейная • штиль',calm='FX1 • штиль',wind='FX1 • ветер',seq='FX1 • ветер, 3–2–1–1',
              adis='FX1 • ветер, ИМУ по ADIS',common='Общая R, средняя',rins='Общая R от БИНС',rdual='Общая R от ОФК-1')
colors = ['#b64820','#006991']
channels = ['БИНС → ОФК-2','БИНС + ГНСС → ОФК-1 → ОФК-2']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.titleweight':'bold'})

def save(fig,key):
    fig.savefig(DOC/(key+'.png'),dpi=165,bbox_inches='tight')
    plt.close(fig)


def table(name,rows):
    with open(DOC/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)


def diagnostics():
    rows = [['case','n','INS_pct','dual_pct','gain_pct','diff_pp','lo95_pp','hi95_pp','wins']]
    details = [['case','channel','NIS','NEES8','coverage3','lag1_max_abs',*NAMES]]
    cases = [['case','seed','INS_pct','dual_pct']]
    for key in labels:
        d = np.load(OUT/f'classic_{key}.npz')
        e,p,v = d['err'][:,:,-1],d['p'][:,:,-1],d['v']
        ae = 100*abs(e/target)
        n = len(e)
        m = ae.mean(axis=2)
        a,b = m.mean(axis=0)
        diff = m[:,0]-m[:,1]
        h = {16:2.13145,40:2.02269}[n]*np.std(diff,ddof=1)/np.sqrt(n)
        rows.append([key,n,a,b,100*(1-b/a),a-b,a-b-h,a-b+h,sum(diff>0)])
        cases.extend([key,c[1],*pair] for c,pair in zip(GROUPS[key],m))
        print(key,np.round(rows[-1][1:],3))
        for j in range(2):
            nis = (v[:,j]**2).sum(-1).mean()
            nees = (np.linalg.solve(np.linalg.cholesky(p[:,j]),e[:,j,:,None])**2).sum(1).mean()
            cover = (abs(e[:,j])<=3*np.sqrt(np.diagonal(p[:,j],axis1=-1,axis2=-2))).mean()
            lag = max(abs(np.corrcoef(u[:,1:].ravel(),u[:,:-1].ravel())[0,1]) for u in v[:,j].transpose(2,0,1))
            details.append([key,j,nis,nees,cover,lag,*ae[:,j].mean(0)])
    table('summary',rows)
    table('diagnostics',details)
    table('pairs',cases)
    shutil.copyfile(OUT/'classical_qr.npz',DOC/'qr.npz')
    fig,ax = plt.subplots(figsize=(10,5.6))
    y = np.arange(len(labels))
    for j in range(2):
        bars = ax.barh(y+(j-.5)*.34,[r[2+j] for r in rows[1:]],height=.31,color=colors[j],label=channels[j])
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9)
    ax.set_yticks(y,list(labels.values()))
    ax.invert_yaxis()
    ax.axhline(4.5,color='#aaaaaa',lw=1)
    ax.set_xlim(0,34)
    ax.set_xlabel('Средняя абсолютная относительная ошибка восьми коэффициентов, %')
    ax.set_title('Идентификация к 170-й секунде',loc='left',pad=35)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False)
    save(fig,'comparison')


def panels():
    d = np.load(OUT/'classic_wind.npz')
    e,p = d['err'],d['p']
    fig,axs = plt.subplots(2,4,figsize=(14,6),sharex=True)
    for i,ax in enumerate(axs.flat):
        for j in range(2):
            a = abs(e[:,j,:,i]/target[i]).mean(0)*100
            ax.plot(TIME,a,color=colors[j],label=channels[j],lw=1.8)
        ax.axvspan(120,125,color='grey',alpha=.13)
        ax.set_title(NAMES[i])
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    fig.suptitle('FX1 с ветром   /   Средняя абсолютная относительная ошибка, %   /   40 пар',weight='bold')
    fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.supxlabel('Время, с   •   Серым выделен двойной импульс',y=.075,fontsize=11)
    fig.tight_layout(rect=(0,.10,1,.96))
    save(fig,'curves')
    fig,axs = plt.subplots(2,4,figsize=(14,6),sharex=True)
    for i,ax in enumerate(axs.flat):
        s = 300*np.sqrt(p[0,1,:,i,i])/abs(target[i])
        ax.fill_between(TIME,-s,s,color='#b5dbec',label='Расчётная полоса ±3σ')
        ax.plot(TIME,100*e[0,1,:,i]/abs(target[i]),color='#a13116',label='Ошибка оценки',lw=1.6)
        ax.axhline(0,color='#344454',lw=.8)
        ax.grid(alpha=.2)
        ax.set_title(NAMES[i])
    fig.suptitle('Два контура   /   Ошибка в % от модуля эталона   /   FX1, ветер, первая реализация (6000)',weight='bold')
    fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.supxlabel('Время, с',y=.075,fontsize=11)
    fig.tight_layout(rect=(0,.10,1,.96))
    save(fig,'sigma')
    fig,axs = plt.subplots(1,2,figsize=(12,4.2),sharey=True)
    data = np.load(DOC/'fisher.npz')
    for ax,key,title in zip(axs,['doublet','3211'],['Двойной импульс','3–2–1–1']):
        for j in range(2):
            val = 100*np.sqrt(np.diag(np.linalg.inv(data[f'{key}_wind_dip_{j}'])))
            ax.bar(np.arange(8)+(j-.5)*.36,val,width=.35,color=colors[j],label=channels[j])
        ax.set_xticks(np.arange(8),NAMES)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.25)
    axs[0].set_ylabel('Нижняя граница СКО, %')
    fig.suptitle('Граница Крамера — Рао   /   Локальная модель с белыми шумами, Q для ветра',weight='bold')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.08,1,.95))
    save(fig,'bounds')


if __name__=='__main__':
    diagnostics()
    panels()

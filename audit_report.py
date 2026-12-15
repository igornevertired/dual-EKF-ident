from audit_compare import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write(key,rows):
    with (D/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)


def interval(a):
    assert len(a)==20
    h=2.093024*a.std(ddof=1)/np.sqrt(len(a))
    return [a.mean(),a.mean()-h,a.mean()+h]


def rms(a):
    return np.sqrt(np.mean(a**2,axis=(0,1)))


def analyze():
    rows=[['flight','mode','ofk1','ins','dual','gain_pct','wins','delta_pp','low95','high95','mean_abs_pair_gap','mean_abs_coeff_difference_pct','P90_abs_gap']]
    diagnostics=[['flight','mode','ofk1','channel','NIS','NEES','coverage_pct','alpha_rad','q_rad_s','speed_m_s','theta_rad','post_alpha','post_q','post_speed','post_theta',*NAMES]]
    raw=[['flight','mode','ofk1','seed','ins','dual','delta_pp']]
    for w,m,v in jobs('legacy')+jobs('fixed'):
        d=get(w,m,v)
        err=d['e'][:,:,-1]/target*100
        ae=abs(err)
        a,b=ae.mean(2).T
        delta=a-b
        rows.append([w,m,v,a.mean(),b.mean(),100*(1-b.mean()/a.mean()),int(sum(delta>0)),*interval(delta),
                     abs(delta).mean(),abs(err[:,0]-err[:,1]).mean(),np.percentile(abs(delta),90)])
        raw.extend([w,m,v,k,x,y,x-y] for k,x,y in zip(SEEDS,a,b))
        for j in (0,1):
            p=d['p'][:,j]
            e=d['e'][:,j,-1]
            nees=(np.linalg.solve(np.linalg.cholesky(p),e[:,:,None])**2).sum(1).mean()
            cover=100*(abs(e)<=3*np.sqrt(np.diagonal(p,axis1=-1,axis2=-2))).mean()
            diagnostics.append([w,m,v,j,d['nis'][:,j].mean(),nees,cover,*rms(d['nav'][:,j]),
                                *rms(d['post'][:,j]),*ae[:,j].mean(0)])
        if m in ['paired','white_individual','aux','frozen','ideal','white']:
            print(w,m,v,np.round(rows[-1][3:],4))
    for method,filename in [('native','native_check.npy'),('free','native_free.npy')]:
        native=np.load(OUT/filename)
        for i,w in enumerate(GROUPS):
            err=native[i::2]/target*100
            a,b=abs(err).mean(2).T
            delta=a-b
            rows.append([w,method,'fixed',a.mean(),b.mean(),100*(1-b.mean()/a.mean()),int(sum(delta>0)),*interval(delta),
                         abs(delta).mean(),abs(err[:,0]-err[:,1]).mean(),np.percentile(abs(delta),90)])
            raw.extend([w,method,'fixed',k,x,y,x-y] for k,x,y in zip(SEEDS,a,b))
    write('summary',rows)
    write('diagnostics',diagnostics)
    write('pairs',raw)
    for w in GROUPS:
        old=get(w,'paired','legacy')
        fixed=get(w,'frozen')
        np.testing.assert_allclose(old['e'][:,0],fixed['e'][:,0],atol=1e-10)
        print('speed RMS',w,[rms(d['nav'][:,j])[2] for d,j in [(old,0),(old,1),(fixed,1)]])
        print('post speed RMS',rms(get(w,'paired')['post'][:,0])[2],rms(get(w,'paired')['post'][:,1])[2])
        for r in diagnostics[1:]:
            if r[:3]==[w,'paired','fixed']:
                print('nis nees hit',np.round(r[4:7],2),'errors',np.round(r[-8:],2))


def plot():
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.3))
    colors=['#be5221','#006992']
    for i,w in enumerate(GROUPS):
        ax,bar=axes[i]
        e=get(w,'paired')['e']
        for j,title in enumerate(['БИНС','БИНС + ОФК-1']):
            a=abs(e[:,j]/target).mean((0,2))*100
            ax.plot(TIME,a,label=title,lw=2.6-j,ls=['-','--'][j],color=colors[j])
            values=[abs(get(w,k)['e'][:,j,-1]/target).mean()*100 for k in ['paired','white','white_individual']]
            values.insert(1,100*abs(np.load(OUT/'native_check.npy')[i::2,j]/target).mean())
            bars=bar.barh(np.arange(4)+.33*(j-.5),values,.31,color=colors[j])
            bar.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        ax.set_title(['Двойной импульс','Манёвр 3–2–1–1'][i],loc='left',fontweight='bold')
        ax.set(xlim=(119,170),xlabel='Время, с',ylabel='Средняя ошибка, %')
        ax.grid(alpha=.22)
        ax.set_ylim(bottom=0)
        bar.set_yticks(range(4),['Смещения в ОФК-2','Штатные Q и R','Белый шум\nобщая R','Белый шум\nраздельная R'])
        bar.invert_yaxis()
        bar.set_xlim(0,16)
        bar.set_xlabel('Ошибка на 170-й секунде, %')
        for p in (ax,bar):
            p.spines[['right','top']].set_visible(False)
    fig.suptitle('FX1 в штиле   /   20 пар на манёвр   /   Слева ОФК-2 с оцениванием смещений',weight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.97))
    fig.savefig(D/'holdout.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    analyze()
    plot()

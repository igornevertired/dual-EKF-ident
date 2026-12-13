from maneuver_eval import CASES, OUT, np, NAMES
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def label(key):
    kind,a,u,hold=CASES[key]
    name=f'Дублет ±{a}°' if kind=='doublet' else f'3-2-1-1 ±{a}°, такт {u} с'
    return (name+('' if hold else ', автомат тяги')).replace('.',',')
def stats(pair):
    x,y=pair.mean(axis=0)
    d=pair[:,0]-pair[:,1]
    w=2.093*d.std(ddof=1)/np.sqrt(len(d))
    return [x,y,100*(x-y)/x,x-y,x-y-w,x-y+w,int((d>0).sum())]
def save(file,rows):
    with open(file+'.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        for row in rows:
            writer.writerow([f'{v:.7f}'.replace('.',',') if isinstance(v,(float,np.floating)) else v for v in row])
def main():
    hdr=['Без ОФК-1, %','С ОФК-1, %','Снижение ошибки, %','Разность, п.п.','Нижняя граница 95%, п.п.','Верхняя граница 95%, п.п.','Побед из 20']
    summary=[['Манёвр','Время']+hdr]
    params=[['Манёвр','Время','Коэффициент','Эталон']+hdr+['В ±3σ без ОФК-1, %','В ±3σ с ОФК-1, %']]
    pairs=[['Манёвр','Время','Номер пары','Без ОФК-1, %','С ОФК-1, %']]
    series={}
    curves={}
    for key in CASES:
        with np.load(OUT/f'{key}.npz') as f:
            a,b,ref,t=[f[k] for k in ('estimate','sigma','ref','t')]
        err=100*abs((a-ref)/ref)
        hit=abs(a-ref)<=3*b
        curves[key]=err.mean(axis=(1,3))
        series[key]=[]
        for time,idx in [('120–140 с (без 140)',(t>=120)&(t<140)),('140 с',t==140),('170 с',t==170)]:
            v=err[idx].mean(axis=0)
            q=v.mean(axis=-1)
            series[key].append(q)
            summary.append([label(key),time]+stats(q))
            pairs.extend([[label(key),time,j,*row] for j,row in enumerate(q,200)])
            for j,n in enumerate(NAMES):
                params.append([label(key),time,n,ref[j]]+stats(v[:,:,j])+list(hit[idx,:,:,j].mean(axis=(0,1))*100))
        print(key,[[round(float(v),3) for v in stats(q)] for q in series[key]],int(hit[-1,:,1,2].sum()),int(hit[-1,:,1].all(axis=-1).sum()))
    for group,keys in [('Все 13',list(CASES)),('Четыре при ±3°',['d3','s1','s15','auto3'])]:
        for time,q in zip(['120–140 с (без 140)','140 с','170 с'],np.mean([series[k] for k in keys],axis=0)):
            print(group,time,np.round(stats(q),4))
            summary.append([group,time]+stats(q))
    save('summary',summary)
    save('coefficients',params)
    save('pairs',pairs)
    fig,axes=plt.subplots(1,2,figsize=(12,7.6),sharey=True)
    fig.subplots_adjust(left=.245,right=.97,top=.81,bottom=.12,wspace=.12)
    fig.text(.028,.933,'Как ОФК-1 влияет на ошибку идентификации',fontsize=20,weight='bold',color='#142e46')
    fig.text(.028,.878,'Снижение средней абсолютной относительной ошибки восьми коэффициентов, %   •   20 пар на манёвр',fontsize=12)
    for ax,col,title in zip(axes,[0,2],['Первые 20 с после начала сигнала','Конец моделирования, 170 с']):
        vals=np.array([stats(v[col])[2] for v in series.values()])
        ax.set_title(title,loc='left',size=13,pad=12)
        ax.barh(range(len(vals)),vals,color=['#08796d' if x>=0 else '#b54828' for x in vals],height=.56)
        ax.axvline(0,color='#566577',lw=.8)
        ax.set_xlim(min(0,min(vals))-7,max(0,max(vals))+8)
        for i,x in enumerate(vals):
            ax.text(x+(.65 if x>=0 else -.65),i,f'{x:+.1f}'.replace('.',','),ha='left' if x>=0 else 'right',va='center',fontsize=10)
        ax.set_yticks(range(len(vals)),[label(k) for k in CASES])
        ax.set_ylim(len(vals)-.4,-.6)
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    fig.text(.028,.03,'Плюс означает уменьшение ошибки, минус — увеличение. Эталон рассчитан в точке балансировки.',fontsize=11)
    fig.savefig('maneuvers.png',dpi=180)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
    for key,ax in zip(['d3','s1','s15','auto3'],axes.flat):
        for j,c,l in [(0,'#bf5628','БИНС → ОФК-2'),(1,'#006877','БИНС и ГНСС → ОФК-1 → ОФК-2')]:
            ax.plot(t,curves[key][:,j],color=c,label=l,lw=2)
        ax.axvspan(120,140,color='#768aa6',alpha=.09)
        ax.set_title(label(key),loc='left')
        ax.grid(alpha=.2)
        ax.set_xlim(115,170)
        ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Ошибка идентификации при амплитуде ±3°',weight='bold',fontsize=17)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False)
    fig.supylabel('Средняя ошибка по восьми коэффициентам, %',fontsize=12)
    fig.supxlabel('Время полёта, с',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig('dynamics.png',dpi=170)
if __name__=='__main__':
    main()

from thesis_validation import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.formatter.useoffset':False})
blue='#005589';red='#b63718';green='#00806a';ink='#1c2938'
d=np.load(D/'detail.npz');a=np.load(D/'results.npz')['runs'];ref=d['ref']
t=np.arange(1,301)/5-10
def save(fig,key,legs=0):
    if legs:
        ax=fig.axes[0]
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.025),ncol=legs,frameon=False,fontsize=11)
    fig.savefig(D/(key+'.png'),dpi=280,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def panel(rows=2,h=4.75):
    fig,axes=plt.subplots(rows,2,figsize=(7.1,h))
    fig.subplots_adjust(left=.085,right=.98,bottom=.18 if rows==2 else .126,top=.95,hspace=.6,wspace=.31)
    for i,ax in enumerate(axes.flat):
        ax.grid(alpha=.21)
        ax.tick_params(labelsize=9.5)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlim(-10,50)
        ax.set_xticks([-10,0,10,20,30,40,50])
        for j in [0,10]:ax.axvspan(j,j+5,color='#def2ea',zorder=-2)
        if i>=2*rows-2:ax.set_xlabel('Время, с',labelpad=1)
    return fig,axes.flat
nav=d['nav']
for errors in (False,True):
    fig,axes=panel()
    for j,ax in enumerate(axes):
        ax.set_title(['Северная скорость, м/с','Вертикальная скорость, м/с','Восточная скорость, м/с','Высота, м'][j],pad=3,fontsize=11)
        if errors:
            ax.plot(t,nav[:,2,j]-nav[:,0,j],color=blue,lw=1.1,label='Ошибка ОФК-1')
            for s in [1,-1]:ax.plot(t,s*nav[:,4,j],color=red,ls='--',lw=1,label='Границы ±3σ' if s==1 else None)
        else:
            ax.plot(t,nav[:,1,j],color=red,ls='--',lw=1.5,label='БИНС')
            ax.scatter(t[::3],nav[::3,3,j],s=5,color='#7e8d9c',alpha=.6,label='ГНСС')
            ax.plot(t,nav[:,2,j],color=blue,lw=2.2,label='ОФК-1')
            ax.plot(t,nav[:,0,j],color=ink,lw=1,ls=':',label='FX1')
    save(fig,'ofk1_errors' if errors else 'navigation',2 if errors else 4)
fig,axes=panel(4,7.8)
for j,ax in enumerate(axes):
    ax.set_title(NAMES[j],pad=2)
    ax.plot(t,ref[j]+a[0,3,:,0,j]*abs(ref[j])/100,color=blue,lw=1.5,label='Оценка ОФК-2')
    ax.axhline(ref[j],color=red,ls='--',lw=1.2,label='Значение в балансировке')
save(fig,'parameters',2)
fig,axes=panel(4,7.8)
for j,ax in enumerate(axes):
    ax.set_title(NAMES[j]+', %',pad=2)
    ax.plot(t,a[0,3,:,0,j],color=blue,lw=1.45,label='Ошибка ОФК-2')
    for s in (1,-1):ax.plot(t,s*a[0,3,:,1,j],color=red,ls='--',lw=1,label='Границы ±3σ' if s==1 else None)
save(fig,'full_sigma',2)
fig,ax=plt.subplots(figsize=(7.2,3.35))
m=abs(a[:,:,-1,0]).mean(-1)
for j in range(20):ax.plot([j+1]*2,m[j,2:4],lw=1.3,color='#8da6b6')
for j,label in enumerate(['Без ОФК-1','С ОФК-1']):
    ax.scatter(np.arange(1,21),m[:,2+j],s=18,label=label,color=[red,blue][j])
ax.set_xticks(range(1,21));ax.set_xlabel('Номер пары');ax.set_ylabel('Средняя ошибка, %');ax.grid(axis='y',alpha=.25)
ax.legend(frameon=False,loc='upper center',ncol=2);ax.set_ylim(-2,81)
save(fig,'paired')
fig,ax=plt.subplots(figsize=(7.2,3.15))
for j in [0,1]:
    ax.semilogy(range(1,9),d['spectrum'][j],marker=['o','s'][j],ls=['--','-'][j],color=[red,blue][j],label=['Один дублет','Два дублета'][j])
ax.set_xlabel('Номер сингулярного числа');ax.set_ylabel('Сингулярное число');ax.legend(frameon=False);ax.grid(alpha=.25)
save(fig,'spectrum')
fig,axes=panel(2,5)
for j,ax in enumerate(axes):
    for p in list(ax.patches):p.remove()
    ax.set_xlim(0,20);ax.set_xticks([0,5,10,15,20])
    ax.set_title(['Δα, °','Δq, °/с','ΔV, м/с','Δθ, °'][j],pad=3)
    for y,c,ls,l in [(d['forecast'][0],red,'--','До оценки'),(d['forecast'][3],blue,'-','После оценки'),(d['exact'],ink,':','FX1')]:
        ax.plot(np.arange(1,101)*.2,y[:,j]*(1 if j==2 else 180/np.pi),color=c,ls=ls,label=l,lw=1.6)
save(fig,'transfer',3)

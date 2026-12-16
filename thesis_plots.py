from thesis_validation import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.formatter.use_locale':False})
blue='#075786';red='#a33620';green='#147566'
a=np.load(D/'results.npz')['runs']
e=a[:,:,:,0];b=a[:,:,:,1]
t=np.arange(1,301)*.2-10
def save(fig,key):
    fig.savefig(D/(key+'.png'),dpi=280,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def base(ax):
    ax.grid(alpha=.22);ax.axhline(0,color='gray',lw=.65)
    ax.set_xlim(-10,50)
    for i in [0,10]:ax.axvspan(i,i+5,color='#dfeee9',zorder=-2)
fig,(ax,ay)=plt.subplots(2,1,figsize=(7.1,4.3),sharex=True)
for p in (ax,ay):base(p)
x=np.load(DATA/'confirm1.npz')['x']
ax.plot(np.arange(len(x))/100-10,np.rad2deg(controls_from(x,setup()[1])[:,0]),color=green)
ax.set_ylabel('Δδe, °');ax.set_yticks([-5,0,5])
for j,col,label in [(1,red,'Один дублет'),(3,blue,'Два дублета')]:
    ay.plot(t,np.abs(e[:,j,:,2]).mean(0),color=col,label=label,ls='--' if j==1 else '-')
ay.legend(frameon=False,fontsize=11);ay.set_ylabel('Ошибка Mα, %');ay.set_xlabel('Время от начала первого дублета, с')
save(fig,'program')
fig,axes=plt.subplots(1,2,figsize=(7.4,3.15),sharey=True)
for i,ax in enumerate(axes):
    base(ax)
    if not i:ax.patches[-1].remove()
    ax.set_title(['Один дублет','Два дублета'][i],fontsize=12)
    for j,col in enumerate((red,blue)):
        ax.plot(t,np.abs(e[:,2*i+j]).mean((0,2)),label=['БИНС','БИНС и ГНСС'][j],color=col,ls=['--','-'][j])
    ax.set_xlabel('Время, с')
    ax.set_xticks([-10,0,10,20,30,40,50])
axes[0].set_ylabel('Средняя ошибка, %')
axes[1].legend(frameon=False,fontsize=10,loc='upper right')
save(fig,'comparison')
fig,axes=plt.subplots(4,2,figsize=(7.1,7.25))
fig.subplots_adjust(hspace=.66,wspace=.3)
for j,ax in enumerate(axes.flat):
    ax.grid(alpha=.25);ax.axhline(0,color='gray',lw=.7)
    ax.set_title(NAMES[j],fontsize=12,pad=3)
    for s in [-1,1]:ax.plot(t[124:],s*b[0,3,124:,j],color=red,ls='--',lw=1.2)
    ax.plot(t[124:],e[0,3,124:,j],color=blue,lw=1.5)
    ax.set_xlim(15,50);ax.set_xticks([15,20,30,40,50]);ax.tick_params(labelsize=10)
    if j%2==0:ax.set_ylabel('Ошибка, %',fontsize=10)
    if j>=6:ax.set_xlabel('Время, с',fontsize=11)
save(fig,'sigma')
fig,ax=plt.subplots(figsize=(7.25,3.2))
a1=np.abs(e[:,1,-1]).mean(0);a2=np.abs(e[:,3,-1]).mean(0)
for i,v in enumerate([a1,a2]):
    ax.bar(np.arange(8)+.19*(2*i-1),v,.38,color=[red,blue][i],label=['Один дублет','Два дублета'][i])
ax.set_xticks(range(8),NAMES);ax.set_ylabel('Средняя ошибка, %')
ax.legend(frameon=False,fontsize=11,loc='upper left',ncol=2);ax.set_ylim(0,13.7);ax.grid(axis='y',alpha=.25)
save(fig,'coefficients')

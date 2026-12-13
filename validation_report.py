"""Report validation results from completed paired runs. No selection by error."""
from validation_eval import OUT, MODES, NAMES, CASES, TIME, tag, np
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEST = Path('docs/paired_validation')
GROUPS = {'wind': CASES[:100], 'calm': CASES[100:120], 'bias3': CASES[120:]}
COMPARISONS = [(0,1),(0,2),(3,4),(3,5),(1,2),(4,5)]
WINDOWS = {'120-140': (TIME>=120)&(TIME<140), '140': TIME==140, '170': TIME==170}


def paired_stats(x,y,clusters):
    diff = x-y
    blocks = np.array([diff[clusters==k].mean() for k in np.unique(clusters)])
    n = len(blocks)
    # Independent wind histories in the primary study, sensor draws for fixed histories.
    t = {5:2.776445,20:2.093024}[n]
    margin = t*blocks.std(ddof=1)/np.sqrt(n)
    return [len(x), x.mean(),y.mean(),100*diff.mean()/x.mean(),int((diff>0).sum()),
            diff.mean(),diff.mean()-margin,diff.mean()+margin,n]


def save(name, table):
    with (DEST/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f,delimiter=';')
        for row in table:
            writer.writerow([f'{v:.8f}'.replace('.',',') if isinstance(v,(float,np.floating)) else v for v in row])


def load_cases(cases):
    values = []
    for case in cases:
        with np.load(OUT/f'result_{tag(case)}.npz') as f:
            assert tuple(f['modes'])==MODES and tuple(f['names'])==NAMES
            np.testing.assert_array_equal(f['t'],TIME)
            delta = abs(f['estimate']-f['ref'])
            values.append((100*delta/abs(f['ref']),delta/f['sigma'],f['nis']))
    return tuple(np.stack(v) for v in zip(*values))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    summary = [['Серия','Время','База','Вариант','Пар','Ошибка базы, %','Ошибка варианта, %',
                'Снижение, %','Побед варианта','Разность, п.п.','Нижняя 95%, п.п.',
                'Верхняя 95%, п.п.','Независимых групп']]
    coefs = [['Серия','Схема','Коэффициент','Ошибка 170 с, %','В пределах 3σ на 170 с, %',
              'В пределах 3σ весь интервал, %']]
    pairs = [['Ветер','Номер','Множитель смещений','Схема','Ошибка 120–140 с, %',
              'Ошибка 140 с, %','Ошибка 170 с, %','Все в 3σ на 170 с','Среднее NIS']]
    winds = [['Ветер','Схема','Ошибка 170 с, %','Все в 3σ на 170 с, %','Среднее NIS']]
    for group,cases in GROUPS.items():
        err,z,nis = load_cases(cases)
        assert err.shape==(len(cases),6,300,8)
        mape = err.mean(axis=-1)
        clusters = np.array([c[0] if group=='wind' else c[1] for c in cases])
        for time,mask in WINDOWS.items():
            score = mape[:,:,mask].mean(axis=-1)
            for i,j in COMPARISONS:
                stats = paired_stats(score[:,i],score[:,j],clusters)
                summary.append([group,time,MODES[i],MODES[j],*stats])
                if time=='170' and i in (0,3):
                    print(group,MODES[j],np.round(stats,3))
        for j,mode in enumerate(MODES):
            for h,name in enumerate(NAMES):
                hit = z[:,j,:,h]<=3
                coefs.append([group,mode,name,err[:,j,-1,h].mean(),100*hit[:,-1].mean(),
                              100*hit.all(axis=1).mean()])
            for i,case in enumerate(cases):
                pairs.append([*case,mode,*[mape[i,j,mask].mean() for mask in WINDOWS.values()],
                              int((z[i,j,-1]<=3).all()),nis[i,j].mean()])
            if group=='wind':
                for w in range(1,6):
                    ids = clusters==w
                    winds.append([w,mode,mape[ids,j,-1].mean(),
                                  100*(z[ids,j,-1]<=3).all(axis=-1).mean(),nis[ids,j].mean()])
        if group=='wind':
            plot(mape,err)
            print('M alpha',err[:,:,-1,2].mean(axis=0))
            print('M alpha within 3 sigma', (z[:,:,-1,2]<=3).sum(axis=0))
            print('all within 3 sigma', (z[:,:,-1]<=3).all(axis=-1).sum(axis=0))
            print('NIS',nis.mean(axis=(0,2)))
    for name,rows in [('summary',summary),('coefficients',coefs),('pairs',pairs),('winds',winds)]:
        save(name,rows)


def plot(mape,err):
    fig,axes = plt.subplots(2,2,figsize=(12,7.6))
    colors = ['#b65529','#006b75','#604897']
    labels = ['БИНС','БИНС + ОФК-1','БИНС + ОФК-1 и учёт ковариации']
    for col,start in enumerate((0,3)):
        ax,bar = axes[:,col]
        ax.set_title(['ОФК-2 без модели порывов','ОФК-2 с оценкой порывов'][col],loc='left',weight='bold')
        for j,(color,label) in enumerate(zip(colors,labels)):
            ax.plot(TIME,mape[:,start+j].mean(axis=0),color=color,label=label,lw=2,ls=['-','-','--'][j])
            bar.bar(np.arange(8)+(j-1)*.26,err[:,start+j,-1].mean(axis=0),width=.25,color=color)
        bar.set_xticks(np.arange(8),NAMES)
        ax.axvspan(120,125,color='#aab4c2',alpha=.25)
        ax.set_xlim(110,170)
        ax.set_xlabel('Время полёта, с')
        for a in (ax,bar):
            a.grid(axis='y',alpha=.25)
            a.set_axisbelow(True)
            a.spines[['top','right']].set_visible(False)
    for row in axes:
        top = max(a.get_ylim()[1] for a in row)
        for a in row:
            a.set_ylim(0,top)
    axes[0,0].set_ylabel('Средняя ошибка, %')
    axes[1,0].set_ylabel('Ошибка на 170 с, %')
    fig.suptitle('Дублет ±3° при ветре   /   5 траекторий × 20 пар',fontsize=17,weight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.89),h_pad=2)
    fig.savefig(DEST/'comparison.png',dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    main()

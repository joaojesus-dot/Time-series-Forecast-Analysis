"""Scientific figures for a completed comparison; no model training occurs."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def render(directory: Path) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    data = json.loads((directory/'comparison.json').read_text())
    rows = data['rows']
    names = [row['model'] for row in rows]
    colors = ['#008d8b' if name=='persistence' else '#284e70' for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    y = list(range(len(rows)))
    axes[0].barh(y, [row['paired_test_mae_c'] for row in rows], color=colors)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('MAE (°C) · lower is better')
    axes[0].set_title(f"Identical {data['support']['paired_forecast_targets']} test targets")
    baseline = rows[0]['paired_test_mae_c']
    axes[0].axvline(baseline, color='#008d8b', linestyle='--', linewidth=1)
    for i,row in enumerate(rows):
        axes[0].text(row['paired_test_mae_c']+.02,i,f"{row['paired_test_mae_c']:.3f}",va='center',fontsize=9)
    axes[0].set_xlim(0,max(row['paired_test_mae_c'] for row in rows)*1.17)
    axes[1].barh(y,[row['common_normal_alert_minutes'] for row in rows],color=colors)
    axes[1].set_yticks(y,names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Minutes alerting in normal periods · lower is better')
    axes[1].set_title(f"Identical {data['support']['common_detector_slots']} decision slots")
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',alpha=.15)
    fig.suptitle('Historical model families on CPU | fictional sensor replay',fontsize=15,fontweight='bold')
    fig.text(.02,-.04,'One constructed event; differences do not establish real-world failure performance.',fontsize=10,color='#475569')
    overview=directory/'comparison.png'
    fig.savefig(overview,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(15,10),sharex=True,sharey=True,layout='constrained')
    for ax,row in zip(axes.flat,rows):
        with (directory/row['model']/'replay.csv').open(newline='',encoding='utf-8') as stream:
            samples=[value for value in csv.DictReader(stream) if value['target_at']>='2026-01-01T04:30:00Z']
        dates=[datetime.fromisoformat(value['target_at']) for value in samples]
        number=lambda value:float(value) if value else float('nan')
        ax.plot(dates,[number(value['observed_c']) for value in samples],color='#163d5c',lw=1.4,label='Observed')
        ax.plot(dates,[number(value['forecast_c']) for value in samples],color='#009a96',lw=1,label='3-min forecast')
        flagged=[i for i,value in enumerate(samples) if value['alert']=='True']
        ax.scatter([dates[i] for i in flagged],[number(samples[i]['observed_c']) for i in flagged],color='#b84335',s=10,marker='v',zorder=4)
        ax.axvspan(datetime.fromisoformat('2026-01-01T05:00:00+00:00'),datetime.fromisoformat('2026-01-01T05:15:00+00:00'),color='#f2cd75',alpha=.25)
        ax.set_title(row['model'])
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[30,0]))
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    axes[0,0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Observed readings and forecasts issued three minutes earlier | CPU',fontsize=16,fontweight='bold')
    fig.supxlabel('1 January 2026 · UTC · red markers show residual alerts')
    fig.supylabel('Fictional temperature (°C)')
    streams=directory/'replay_all_models.png'
    fig.savefig(streams,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return [overview,streams]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    for path in render(args.directory):
        print(path.resolve())

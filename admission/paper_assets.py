import csv
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import statistics as st
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'reproduced'
METHODS=('R0','R1-C','R1','QPA-v2')
COLORS=dict(zip(METHODS,('#8A9097','#C18746','#356A93','#668467')))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(fig,name):
    fig.canvas.draw()
    fig.savefig(HERE/f"figures/{name}.pdf")
    fig.savefig(HERE/f"figures/{name}.svg")
    fig.savefig(HERE/f"figures/{name}.png",dpi=240)
    plt.close(fig)

def panel(ax,label,title):
    ax.set_title(f"({label}) {title}",loc="left",fontweight="bold",pad=7)

def tables(d):
    def f2(v):
        return str(Decimal(str(round(v,6))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
    lines=[r'\begin{tabular}{llrrrrrr}',r'\toprule',r'$N$/mix & $\tau$ & \multicolumn{3}{c}{Discovery} & \multicolumn{3}{c}{Confirmation} \\',r' & (s) & $\Delta\bar T$ & $G$ & wins & $\Delta\bar T$ & $G$ & wins \\',r'\midrule']
    for count in (22,44):
        for mix in ('straight','turning'):
            for tau in (1.,1.3):
                cs=[next(g for g in d['cells'] if (g['cohort'],g['count'],g['mix'],g['tau'])==(cohort,count,mix,tau)) for cohort in ('Discovery','Confirmation')]
                values=[]
                for g in cs:
                    v=g['delta_per_vehicle_s']['mean']
                    values += [('+' if v>=0 else '')+f2(v),f"{g['gain_pct']['mean']:+.1f}",f"{g['delta_team_s']['wins']}/5"]
                lines.append(f"{count}/{'S' if mix=='straight' else 'T'} & {tau:.1f} & " + ' & '.join(values) + r" \\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{tabular}{llrrrr}',r'\toprule',r'\multicolumn{6}{l}{Confirmation: completion and execution/risk summaries} \\',r'Method & complete & $J$ & EB & XA & $j_{\max}$ \\']
    for m in METHODS:
        a=next(a for a in d['methods'] if a['cohort']=='Confirmation' and a['method']==m)
        display='QPA' if m=='QPA-v2' else m
        lines.append(f"{display} & 40/40 & {f2(a['team_s'])} & {a['emergency_events']} & {f2(a['crossing_alerts'])} & {a['jerk_max']:.0f} " + r"\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (HERE/'tables/results.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def figures(d):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":8,
        "axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,
        "pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False})
    # Figure 1 uses the measured road geometry; the admission flow is a schematic.
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.12),gridspec_kw={"width_ratios":[1,1.55]},layout="constrained")
    ax=axs[0];net=ET.parse(ROOT/"assets/l2a.net.xml").getroot()
    j=net.find("junction[@id='center']");xy=np.array([[float(v) for v in q.split(',')] for q in j.get('shape').split()])
    ax.fill(xy[:,0],xy[:,1],color="#EBEFF3",zorder=0)
    cx,cy=float(j.get('x')),float(j.get('y'))
    for edge in net.findall('edge'):
        for lane in edge.findall('lane'):
            pts=np.array([[float(v) for v in q.split(',')] for q in lane.get('shape').split()])
            pts[:,0]=np.clip(pts[:,0],cx-42,cx+42);pts[:,1]=np.clip(pts[:,1],cy-39,cy+39)
            ax.plot(pts[:,0],pts[:,1],color="#BCC3CA" if edge.get('id').startswith(':') else '#7F8993',lw=.55)
    gate_points={}
    for edge in net.findall('edge'):
        if edge.get('id') not in ('w2c','e2c','s2c','n2c'):continue
        for lane in edge.findall('lane'):
            pts=np.array([[float(v) for v in q.split(',')] for q in lane.get('shape').split()])
            u=(pts[-1]-pts[-2]);u=u/np.linalg.norm(u);normal=np.array([-u[1],u[0]])
            gate=pts[-1]-15*u;gate_points[edge.get('id')]=gate
            a,b=gate-1.6*normal,gate+1.6*normal
            ax.plot([a[0],b[0]],[a[1],b[1]],color=COLORS['R1'],lw=2)
    ax.scatter([cx-19,cx+4.8],[cy-4.8,cy-18],s=24,c=[COLORS['R1'],COLORS['R1-C']],zorder=5)
    ax.annotate('15 m boundary',xy=gate_points['w2c'],xytext=(cx-40,cy+30),fontsize=7,
                arrowprops=dict(arrowstyle='-',lw=.6))
    ax.set(xlim=(cx-45,cx+45),ylim=(cy-42,cy+42),aspect='equal');ax.axis('off')
    panel(ax,'a','Intersection geometry')
    ax=axs[1];ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off');panel(ax,'b','R1: speed gating before entry')
    boxes=[(.1,3.35,9.8,.9,'Current states + map conflicts / priority'),(.1,1.95,4.5,.9,'Within 15 m?\nOccupied foe or priority arrival?'),(5.4,1.95,4.5,.9,'Yes: stopping-speed envelope\nNo: lane-limit cruise'),(.1,.45,9.8,.9,'Shared acceleration / command-jerk limiter\nSUMO native longitudinal and right-of-way checks')]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07',fc='#F1F5F8',ec='#8795A3',lw=.7))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7)
    for x1,y1,x2,y2 in [(2.3,3.28,2.3,2.92),(4.7,2.4,5.3,2.4),(7.6,1.88,7.6,1.42)]:
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,lw=.7,color='#596874'))
    save(fig,'fig1_control')

    fig,axs=plt.subplots(1,2,figsize=(7.16,2.65),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
    ax=axs[0];panel(ax,'a','Paired team-time changes')
    for ci,cohort in enumerate(('Discovery','Confirmation')):
        color='#A6AFB9' if ci==0 else COLORS['R1']
        for ix,(count,mix,tau) in enumerate((c,m,t) for c in (22,44) for m in ('straight','turning') for t in (1.,1.3)):
            ps=[p for p in d['pairs'] if p['cohort']==cohort and p['reference']=='R1-C' and (p['count'],p['mix'],p['tau'])==(count,mix,tau)]
            vals=[p['delta_team_s'] for p in ps];y=ix+(ci-.5)*.25
            ax.scatter(vals,np.linspace(y-.075,y+.075,5),s=10,alpha=.8,
                facecolors='none' if ci==0 else color,edgecolors='#707780' if ci==0 else color,
                linewidths=.7,label=cohort if ix==0 else None)
            ax.scatter(st.mean(vals),y,s=27,marker='D',facecolors='none' if ci==0 else color,edgecolors=color,zorder=4)
    ax.axvline(0,c='#555',lw=.6);ax.set_yticks(range(8),['22 S 1.0','22 S 1.3','22 T 1.0','22 T 1.3','44 S 1.0','44 S 1.3','44 T 1.0','44 T 1.3']);ax.invert_yaxis()
    ax.set_xlabel('Paired cumulative time difference (vehicle-s)');ax.legend(loc='lower left',frameon=False)
    ax=axs[1];panel(ax,'b','Queue and other time')
    cats=[('Discovery',44,'straight'),('Confirmation',44,'straight'),('Discovery',22,'turning'),('Confirmation',22,'turning')]
    comps=[('Upstream queue','upstream_queue_s','#7A9BB9'),('Entrance queue','entrance_queue_s',COLORS['R1']),('Other time',None,'#C2C7CC')]
    for i,(cohort,count,mix) in enumerate(cats):
        g=next(g for g in d['groups'] if (g['cohort'],g['count'],g['mix'])==(cohort,count,mix));neg=pos=0
        for label,key,color in comps:
            v=g[key] if key else g['delta_team_s']['mean']-g['upstream_queue_s']-g['entrance_queue_s']
            left=neg if v<0 else pos;ax.barh(i,v,left=left,height=.55,color=color,label=label if i==0 else None)
            if v<0:neg+=v
            else:pos+=v
        ax.plot(g['delta_team_s']['mean'],i,'D',ms=3,color='#222')
    ax.axvline(0,c='#555',lw=.6);ax.set_yticks(range(4),['44 S: discovery','44 S: confirmation','22 T: discovery','22 T: confirmation']);ax.invert_yaxis()
    ax.set_xlabel('Mean time difference (vehicle-s)');ax.legend(loc='lower left',frameon=False)
    save(fig,'fig2_queue_effects')


def passage_figure():
    evidence_data = load(ROOT/'data/illustrative_events.json')
    pair, passage = evidence_data['pair'], evidence_data['passage']
    with (ROOT/'data/illustrative_trace.csv').open(encoding='utf-8-sig') as f:
            trace = list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
            'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'legend.fontsize':7,
            'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(7.16,2.15),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.07,right=.99,bottom=.24,top=.84,wspace=.52)
    colors={'R1-C':'#707070','R1':'#176B95'}
    for method in ['R1-C','R1']:
            points=[r for r in trace if r['method']==method and r['vehicle']==pair['cav']]
            axes[0].plot([float(r['time']) for r in points],[float(r['speed']) for r in points],
                         color=colors[method],ls='--' if method=='R1-C' else '-',lw=1.1,label=method)
    events=passage['R1'][pair['cav']]['gate_events']
    for a,b in zip(events,events[1:]):
            if a['event']=='closed':axes[0].axvspan(a['time'],b['time'],color='#B5D7E5',alpha=.55,lw=0)
    axes[0].set_ylabel('CAV speed (m/s)')
    axes[0].set_ylim(-.25,15)
    axes[0].set_title('(a) cav_24: actual speed and gate',loc='left',pad=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.51,-.005),ncol=2,frameon=False)
    labels=[]
    for y,(vehicle,method) in enumerate([(pair['cav'],'R1-C'),(pair['cav'],'R1'),
                                           (pair['hdv'],'R1-C'),(pair['hdv'],'R1')]):
            e=passage[method][vehicle]
            axes[1].broken_barh([(e['entry'],e['clear']-e['entry'])],(y-.22,.44),facecolors=colors[method])
            labels.append(f'{vehicle} {method}')
    for y,method,key in [(4,'R1-C','release_follower_cruise'),(5,'R1','release_follower_r1')]:
            axes[1].plot(pair[key],y,marker='D',color=colors[method],ms=3)
            labels.append(f"{pair['release_follower']} {method}")
    axes[1].set_yticks(range(6),labels)
    axes[1].set_ylim(5.6,-.6)
    axes[1].set_title('(b) Passage bars / release diamonds',loc='left',pad=8)
    for ax in axes:
            ax.set_xlim(44.5,95.5)
            ax.set_xticks([50,70,90])
            ax.set_xlabel('Simulation time (s)')
            ax.axvline(pair['trigger_time'],color='#A05A2C',ls='-.',lw=.7)
    fig.canvas.draw()
    fig.savefig(HERE/'figures/fig3_passage.pdf')
    fig.savefig(HERE/'figures/fig3_passage.svg')
    fig.savefig(HERE/'figures/fig3_passage.png',dpi=300)
    plt.close(fig)

def execution_table():
    summary=load(ROOT/'data/gate_event_summary.json')
    lines=[r'\begin{tabular}{lrr}',r'\toprule',r'Measure & Discovery & Confirmation \\',r'\midrule']
    d,c=summary['discovery'],summary['confirmation']
    data=[('CAVs with a gate closure',d['gated_cavs'],c['gated_cavs']),
              ('First-closure speed, median (m/s)',d['activation']['activation_speed_mps']['median'],c['activation']['activation_speed_mps']['median']),
              ('First command nonnegative',d['gated_cavs'],c['gated_cavs']),
              ('Braking benchmark exceeds buffer',d['flags']['ramp_unreachable']['count'],c['flags']['ramp_unreachable']['count']),
              (r'First closure reaches $v\leq0.1$ m/s',d['flags']['first_episode_stop']['count'],c['flags']['first_episode_stop']['count']),
              ('Entry during any closed interval',d['flags']['entry_while_closed']['count'],c['flags']['entry_while_closed']['count'])]
    for label,a,b in data:
            if isinstance(a,float): values=f'{a:.2f} & {b:.2f}'
            elif label=='CAVs with a gate closure': values=f'{a}/840 & {b}/840'
            else:values=f'{a}/494 & {b}/508'
            lines.append(label+' & '+values+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (HERE/'tables/execution.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

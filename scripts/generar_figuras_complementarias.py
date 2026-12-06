"""Figuras complementarias de MagSwarm-RL a partir de los datos versionados.

Desde la raíz: .venv/bin/python scripts/generar_figuras_complementarias.py
No entrena ni simula. No sobrescribe resultados oficiales. Las bandas de las
curvas representan +/- 1 DE muestral entre semillas, no IC bootstrap.
"""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURVAS = ROOT / 'stages/05_entrenamiento/output/curvas'
EXTRA = ROOT / 'stages/05_entrenamiento/output/experimentos_extra'
EVAL = ROOT / 'stages/06_evaluacion/output'
TAREAS = ROOT / 'stages/04_tareas_recompensas/output'
SEEDS = range(5)
COLORS = {'Manual': '#666666', 'PPO propio': '#4477AA',
          'PPO SB3 alternativo': '#66CCEE', 'PPO SB3 equivalente': '#66CCEE',
          'SAC denso': '#228833', 'SAC + HER': '#CC6677', 'SAC ralo sin HER': '#AA3377'}
INPUTS = set()


def rows(path):
    INPUTS.add(str(path.relative_to(ROOT)))
    with path.open(encoding='utf-8', newline='') as f:
        result = list(csv.DictReader(f))
    if not result:
        raise ValueError(f'CSV vacío: {path}')
    return result


def values(rs, key):
    a = np.array([float(r[key]) for r in rs])
    if not np.isfinite(a).all():
        raise ValueError(f'Valores no finitos: {key}')
    return a


def curve(folder, prefix, field='exito'):
    ref = None
    series = []
    for k in SEEDS:
        path = folder / f'{prefix}_s{k}.csv'
        rs = rows(path)
        x, y = values(rs, 'pasos'), values(rs, field)
        if np.any(np.diff(x) <= 0) or (ref is not None and not np.array_equal(x, ref)):
            raise ValueError(f'Evaluaciones no alineadas dentro del método: {path}')
        if field == 'exito' and np.any((y < 0) | (y > 100)):
            raise ValueError(f'Éxito fuera de rango: {path}')
        ref = x
        series.append(y)
    return ref, np.stack(series)


def finish(fig, out, name, note=''):
    if note:
        fig.text(0.5, 0.015, note, ha='center', va='bottom', fontsize=9, wrap=True)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out / (name + '.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('OK:', name + '.png', flush=True)


def learning(out, name, title, folder, methods, baseline=None, field='exito', warmup=False):
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for label, prefix in methods:
        x, y = curve(folder, prefix, field)
        m, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
        lo, hi = m-sd, m+sd
        if field == 'exito':
            lo, hi = np.clip(lo, 0, 100), np.clip(hi, 0, 100)
        color = COLORS[label]
        ax.plot(x/1000, m, marker='o', markersize=3, lw=1.8, color=color, label=label)
        ax.fill_between(x/1000, lo, hi, color=color, alpha=.13)
    if baseline:
        _, y = curve(folder, baseline, field)
        ax.axhline(y.mean(), color=COLORS['Manual'], ls='--', label='Manual (5 tandas)')
    if warmup:
        ax.axvline(10, color='#777777', ls=':', label='Inicio de actualizaciones SAC')
    ax.set(title=title, xlabel='Pasos de entorno (miles)',
           ylabel='Éxito (%)' if field == 'exito' else 'Retorno medio por episodio')
    if field == 'exito':
        ax.set_ylim(-3, 103)
    ax.grid(alpha=.2)
    ax.legend(fontsize=9, loc='best')
    finish(fig, out, name, 'Media de 5 semillas; banda ±1 DE muestral (no IC). Sin interpolación entre métodos.')


def independent():
    groups = {'Manual': [rows(EVAL / 'joaco_baseline_reach/episodes.csv')]}
    for label, prefix in [('SAC denso', 'sac'), ('SAC + HER', 'sac_her'), ('SAC ralo sin HER', 'sac_sparse')]:
        groups[label] = [rows(EVAL / f'joaco_{prefix}_s{k}_last/episodes.csv') for k in SEEDS]
    for label, policies in groups.items():
        for r in policies:
            if sorted(int(x['seed']) for x in r) != list(range(1000, 1100)):
                raise ValueError(f'{label}: se esperaban los 100 escenarios 1000–1099')
            if not np.isin(values(r, 'exito'), [0, 1]).all():
                raise ValueError(f'{label}: éxito no binario')
    return groups


def metric(rs, field):
    if field == 'exito':
        return 100 * values(rs, field).mean()
    if field == 'tiempo':
        good = [r for r in rs if float(r['exito']) == 1]
        return .05 * values(good, 'pasos_hasta_exito').mean() if good else np.nan
    return values(rs, field).mean()


def independent_plots(out, groups):
    fields = [('exito', 'Éxito (%)'), ('tiempo', 'Tiempo hasta éxito (s)'),
              ('energia_media', 'Indicador energético'), ('suavidad_media', 'Variación de acción'),
              ('distance', 'Distancia final (mm)'), ('pasos', 'Pasos por episodio')]
    labels = list(groups)
    short = ['Manual', 'SAC', 'SAC+HER', 'SAC ralo']
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (field, title) in zip(axes.flat, fields):
        for j, (label, policies) in enumerate(groups.items()):
            data = [r for policy in policies for r in policy]
            mean = metric(data, field)
            individual = [metric(policy, field) for policy in policies]
            ax.bar(j, mean, color=COLORS[label], alpha=.75, width=.65)
            ax.scatter(j + np.linspace(-.17, .17, len(individual)), individual,
                       s=18, color='black', zorder=3)
            ax.annotate(f'{mean:.2f}'.rstrip('0').rstrip('.'), (j, mean), xytext=(0, 5),
                        textcoords='offset points', ha='center', fontsize=8)
        ax.set_xticks(range(len(labels)), short, rotation=18, ha='right')
        ax.set_title(title)
        ax.margins(y=.20)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Reach — evaluación independiente de los modelos finales')
    finish(fig, out, 'reach_metricas_independientes',
           'Barras: media de episodios; puntos: políticas individuales (manual: 1). Tiempo sólo en éxitos. Energía: proxy, no joules.')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tau = np.linspace(0, 100, 1001)
    for label, policies in groups.items():
        scores = np.array([metric(p, 'exito') for p in policies])
        ax.plot(tau, (scores[:, None] >= tau).mean(axis=0), color=COLORS[label],
                lw=2, label=label)
    ax.set(title='Reach — perfil empírico independiente', xlabel='Umbral de éxito (%)',
           ylabel='Fracción de políticas que alcanzan el umbral', ylim=(-.03, 1.03), xlim=(0,100))
    ax.grid(alpha=.2); ax.legend()
    finish(fig, out, 'reach_perfil_independiente', '100 escenarios comunes por política; 5 políticas por variante SAC y un controlador manual.')
    # Ablación: mismas recompensas ralas, evaluaciones distintas.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for j, (label, prefix) in enumerate([('SAC ralo sin HER', 'sac_sparse'), ('SAC + HER', 'sac_her')]):
        _, y = curve(CURVAS, prefix)
        data = [y[:, -1], np.array([metric(p, 'exito') for p in groups[label]])]
        for i, v in enumerate(data):
            x = i + (j-.5)*.34
            ax.bar(x, v.mean(), width=.31, color=COLORS[label], label=label if i == 0 else None)
            ax.scatter(x+np.linspace(-.08,.08,len(v)), v, color='black', s=16, zorder=3)
            ax.text(x, v.mean()+2, f'{v.mean():.1f}%', ha='center', fontsize=9)
    ax.set_xticks([0,1], ['Periódica (20 escenarios)', 'Independiente (100 escenarios)'])
    ax.set(title='Reach — efecto de HER con recompensa rala', ylabel='Éxito (%)', ylim=(0,112))
    ax.grid(axis='y', alpha=.2); ax.legend(loc='lower right')
    finish(fig, out, 'reach_ablacion_her_final', 'Cinco semillas por variante; puntos: éxito de cada política. No son conjuntos de evaluación equivalentes.')


def extras(out):
    rs = rows(EXTRA / 'robustez_n3.csv')
    scores = np.array([[float(r[f's{k}']) for k in SEEDS] for r in rs])
    labels = [r['fisica'] for r in rs]
    fig, ax = plt.subplots(figsize=(9,4.7))
    x = np.arange(len(rs))
    ax.bar(x, scores.mean(axis=1), color=COLORS['SAC + HER'], alpha=.75)
    for i, v in enumerate(scores):
        ax.scatter(i+np.linspace(-.16,.16,5), v, color='black', s=18, zorder=3)
        ax.text(i, v.mean()+2, f'{v.mean():.0f}%', ha='center')
    ax.set_xticks(x, labels, rotation=24, ha='right')
    ax.set(title='Gather N=3 — robustez física sin reentrenamiento', ylabel='Éxito (%)', ylim=(0,110))
    ax.grid(axis='y',alpha=.2)
    finish(fig,out,'gather3_robustez','Cinco políticas, 20 escenarios por política; se varía un parámetro por vez.')
    rs = rows(EXTRA / 'sostener_exito.csv')
    fields = [('exito_alcanzado','Inicial'),('exito_1s_despues','+1 s'),('exito_3s_despues','+3 s'),
              ('exito_5s_despues','+5 s'),('tiempo_en_exito_despues','Tiempo en éxito'),
              ('exito_final','Éxito final'),('todos_adentro_final','Todos dentro al final')]
    fig, ax = plt.subplots(figsize=(10,5))
    for j,n in enumerate([3,5]):
        group = [r for r in rs if int(r['n'])==n]
        if sorted(int(r['semilla']) for r in group)!=list(SEEDS):
            raise ValueError(f'Semillas incompletas en sostener éxito N={n}')
        for i,(field,_) in enumerate(fields):
            v=values(group,field); x=i+(j-.5)*.35
            ax.bar(x,v.mean(),width=.32,color=['#4477AA','#CC6677'][j],label=f'N={n}' if i==0 else None)
            ax.scatter(x+np.linspace(-.08,.08,5),v,color='black',s=13,zorder=3)
    ax.set_xticks(range(len(fields)),[label for _,label in fields],rotation=23,ha='right')
    ax.set(title='Gather — persistencia después del primer éxito',ylabel='Porcentaje (%)',ylim=(0,110))
    ax.grid(axis='y',alpha=.2);ax.legend()
    finish(fig,out,'gather_mantenimiento','Cinco políticas por N, 20 episodios por política, sin corte por primer éxito. Puntos: cada semilla.')


def reward_gate(out):
    fig,ax=plt.subplots(figsize=(7,4.5))
    for i,(label,prefix) in enumerate([('Reach','baseline'),('Gather N=3','baseline_gather_n3'),('Gather N=5','baseline_gather_n5')]):
        rs=[r for k in SEEDS for r in rows(TAREAS/f'{prefix}_s{k}_reward_check.csv')]
        v=values(rs,'baseline_supera_random_pct'); pairs=values(rs,'pares')
        m=np.average(v,weights=pairs)
        ax.bar(i,m,color='#4477AA',alpha=.75,width=.6)
        ax.scatter(i+np.linspace(-.15,.15,len(v)),v,color='black',s=20,zorder=3)
        ax.text(i,m+2,f'{m:.0f}%',ha='center')
    ax.axhline(95,ls='--',color='#AA3377',label='Gate interno: 95%')
    ax.set_xticks(range(3),['Reach','Gather N=3','Gather N=5'])
    ax.set(title='Validación de recompensas — manual frente a aleatorio',ylabel='Pares con mayor retorno manual (%)',ylim=(0,110))
    ax.grid(axis='y',alpha=.2);ax.legend()
    finish(fig,out,'validacion_recompensas','Cinco tandas por tarea. Puntos: porcentaje por tanda; barras: promedio ponderado por número de pares.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida',type=Path,default=ROOT/'runs/figuras_complementarias')
    args=parser.parse_args()
    out=args.salida.resolve();out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    sac=[('SAC denso','sac'),('SAC + HER','sac_her'),('SAC ralo sin HER','sac_sparse')]
    ppo=[('PPO propio','ppo_propio'),('PPO SB3 alternativo','ppo_sb3')]
    g3=[('PPO propio','ppo_propio_gather'),('PPO SB3 equivalente','ppo_sb3_gather'),('SAC + HER','sac_her_gather')]
    learning(out,'reach_curvas_todos','Reach — aprendizaje comparado',CURVAS,ppo+sac,'baseline',warmup=True)
    learning(out,'reach_curvas_sac_her','Reach — SAC y ablación de HER',CURVAS,sac,'baseline',warmup=True)
    learning(out,'gather3_curvas','Gather N=3 — aprendizaje comparado',CURVAS/'n3',g3,'baseline_gather',warmup=True)
    learning(out,'gather5_curvas','Gather N=5 — aprendizaje',CURVAS/'n5',[('SAC + HER','sac_her_gather')],'baseline_gather',warmup=True)
    learning(out,'reach_retornos_densos','Reach — retorno con recompensa densa',CURVAS,ppo+sac[:1],'baseline',field='recompensa_media')
    learning(out,'reach_retornos_ralos','Reach — retorno con recompensa rala',CURVAS,sac[1:],field='recompensa_media',warmup=True)
    independent_plots(out, independent())
    extras(out)
    reward_gate(out)
    names=sorted(p.name for p in out.glob('*.png'))
    (out/'fuentes.txt').write_text('Datos de entrada (rutas relativas al repositorio):\n'+'\n'.join(sorted(INPUTS))+'\n',encoding='utf-8')
    with ZipFile(out/'figuras_complementarias.zip','w',ZIP_DEFLATED) as z:
        for name in names+['fuentes.txt']:
            z.write(out/name,arcname=name)
    print(f'\n{len(names)} figuras y ZIP en {out}')


if __name__=='__main__':
    main()

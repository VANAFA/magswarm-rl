# Evidencias de Joaquín — MagSwarm RL

Resultados de Llevar (SAC, SAC + HER y SAC Sparse), controladores manuales y diagnóstico, 23–25/11/2026.

- `magswarm_curvas_llevar.png`: media y desviación estándar entre cinco semillas, evaluación periódica.
- `joaco_perfil_desempeno.png`: perfil empírico de éxito de las políticas finales.
- `joaco_comparacion_fisica.png`: comparación de pasos, indicador de energía y variación de acciones.
- `joaco_diagnostico_her.png`: comparación entre checkpoints de 90k y 100k de HER s0.
- `joaco_resultados_informe.md`: borrador de metodología, resultados, diagnóstico y limitaciones.
- `corridas/`: copia de cinco archivos de trazabilidad por cada una de las quince corridas (sin pesos).
- `registro_joaco.md`: entradas para incorporar al registro acumulativo de la etapa 05, sin sobrescribir el registro del equipo.

Los CSV originales de etapas 04, 05 y 06 se conservan en sus rutas existentes. Los modelos siguen en `runs/`, excluido por Git; conservar copia externa y compartir con el equipo. Las figuras son análisis exploratorios; la comparación oficial con rliable y PPO está pendiente. No se incluye un script independiente de regeneración de las figuras en este paquete.

Las diez corridas originales registran el mismo HEAD; nueve registraron `dirty: true`. Las cinco Sparse registran otro HEAD y cuatro `dirty: true`. No se ha reconstruido el diff exacto en cada ejecución. La presencia de archivos generados sin seguimiento es una explicación posible, no una verificación del contenido del árbol.

## Evidencias adicionales

- `joaco_ablacion_her.png` y `joaco_ablacion_resultados.md`: impacto de HER con recompensa rala fija.
- `joaco_robustez_friccion.png`, `joaco_robustez_resultados.md` y `joaco_robustez_resumen.csv`: robustez en Llevar.
- `videos/`: seis MP4 ilustrativos y JSON, sin selección posterior por éxito.
- `corridas/benchmark_sparse_cpu.csv` y `corridas/benchmark_sparse_gpu.csv`: tiempos exploratorios, no corridas oficiales.
- Evaluaciones de Juntar manual: `../joaco_baseline_gather_n3/` y `../joaco_baseline_gather_n5/`; resumen en `stages/04_tareas_recompensas/output/tarea_N2.md`.

Pendientes: decisión grupal sobre gate y comparación RL de Juntar. La selección de evidencias para la entrega se realizará después de completar las responsabilidades.

# Evidencias de Joaquín — MagSwarm RL

Resultados de Llevar (SAC y SAC + HER), controladores manuales y diagnóstico, 23–24/11/2026.

- `magswarm_curvas_llevar.png`: media y desviación estándar entre cinco semillas, evaluación periódica.
- `joaco_perfil_desempeno.png`: perfil empírico de éxito de las políticas finales.
- `joaco_comparacion_fisica.png`: comparación de pasos, indicador de energía y variación de acciones.
- `joaco_diagnostico_her.png`: comparación entre checkpoints de 90k y 100k de HER s0.
- `joaco_resultados_informe.md`: borrador de metodología, resultados, diagnóstico y limitaciones.
- `corridas/`: copia de cinco archivos de trazabilidad por cada una de las diez corridas (sin pesos).
- `registro_joaco.md`: entradas para incorporar al registro acumulativo de la etapa 05, sin sobrescribir el registro del equipo.

Los CSV originales de etapas 04, 05 y 06 se conservan en sus rutas existentes. Los modelos siguen en `runs/`, excluido por Git; conservar copia externa y compartir con el equipo. Las figuras son análisis exploratorios; la comparación oficial con rliable y PPO está pendiente. No se incluye un script independiente de regeneración de las figuras en este paquete.

El HEAD registrado es el mismo para las diez corridas, pero nueve registraron `dirty: true`. No se ha reconstruido el diff exacto en cada ejecución. La presencia de archivos generados sin seguimiento es una explicación posible, no una verificación del contenido del árbol.

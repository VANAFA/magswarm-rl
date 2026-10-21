# Física magnética de referencia (Layer 3)

Mesa en el plano z = 0. Fuente k: dipolo vertical en (sₖ, −h) con momento mₖ = uₖ·m_max·ẑ, uₖ ∈ [−1, 1].
Punto de la mesa p; r = (p − sₖ, h); ρ = ‖p − sₖ‖.

## Campo de un dipolo

B(r) = (μ₀ / 4π) · [3 r̂ (r̂·m) − m] / ‖r‖³

Para el dipolo vertical evaluado en la mesa (con C = μ₀ m / 4π):

- B_ρ = C · 3hρ / (ρ² + h²)^{5/2}   (radial, hacia afuera si m > 0)
- B_z = C · (2h² − ρ²) / (ρ² + h²)^{5/2}
- ‖B‖² = C² · (4h² + ρ²) / (ρ² + h²)⁴   → máximo en ρ = 0, monótona decreciente

Con dos fuentes, B = B₁ + B₂ y ‖B‖² = ‖B₁‖² + ‖B₂‖² + 2 B₁·B₂. El término cruzado depende del **signo
relativo** u₁u₂: por eso la polaridad importa aunque las partículas sean blandas.

## Partícula blanda (hierro)

Esfera de radio a, volumen V = 4πa³/3. Momento inducido (régimen lineal, dominado por desmagnetización):

m_p = V · χ_eff · B / μ₀,   con χ_eff = 3(μ_r − 1)/(μ_r + 2) ≈ 3 para μ_r ≫ 1

Saturación: ‖m_p‖ ≤ V·M_s. En la zona lineal:

F = (V χ_eff / 2μ₀) · ∇‖B‖²   (sólo componentes en el plano; la mesa absorbe F_z)

En saturación: F = V M_s ∇‖B‖.

Una sola fuente, zona lineal (fuerza radial, negativa = hacia la fuente):

F_ρ = −(V χ_eff / 2μ₀) · C² · 6ρ(5h² + ρ²) / (ρ² + h²)⁵

- Equilibrio estable en ρ = 0 (la partícula queda justo encima de la fuente).
- Fuerza máxima en ρ* ≈ 0.342 h (raíz de 7t⁴ + 42t² − 5 = 0, con t = ρ/h).
- Lejos de la fuente, F ~ ρ⁻⁷: el radio de captura escala con h. Este es el parámetro de diseño clave.

## Interacción entre partículas (dipolo-dipolo)

r = x_j − x_i, r = ‖r‖. Fuerza sobre j debida a i:

F_ij = (3μ₀ / 4π r⁵) · [ (m_i·r) m_j + (m_j·r) m_i + (m_i·m_j) r − 5 (m_i·r)(m_j·r) r / r² ]

- Momentos alineados con r (cabeza-cola): atracción → se forman cadenas (en los flancos de la fuente,
  donde B es casi horizontal).
- Momentos perpendiculares a r (lado a lado): repulsión → justo encima de la fuente, donde B es casi
  vertical, las partículas se separan.
- Simplificación habitual: m_i se calcula con el campo de las fuentes solamente (sin inducción mutua).
- Verificación: Σ_i Σ_j F_ij = 0 (tercera ley).

## Contacto, arrastre, fricción

- Repulsión blanda: F = k_c · max(0, a_i + a_j − d) · n̂; ídem contra paredes y obstáculos.
- Sobreamortiguado: γ_i ẋ_i = ΣF, con γ_i = 6πηa_i (Stokes). La velocidad terminal escala ~a²: las partículas
  grandes son más rápidas, y eso permite la tarea de clasificación por tamaño.
- Fricción estática opcional: si ‖F_plano‖ < μ_s·N la partícula no se mueve (zona muerta).
- Estabilidad de Euler explícito: Δt < γ / k_c.

## Unidades adimensionales sugeridas

- Longitud: h. Fuerza: F₀ = (V χ_eff / 2μ₀) · (μ₀ m_max / 4π)² / h⁷. Tiempo: τ = γ h / F₀.
- Quedan pocos parámetros adimensionales: L/h, a/h, la razón entre la fuerza dipolar entre partículas y F₀,
  k_c·h/F₀, μ_s·N/F₀. Calibrarlos para que (i) la captura funcione a ~1–2 h, (ii) se vean cadenas,
  (iii) la integración sea estable con ~10 sub-pasos por acción.

## Tests mínimos

1. ‖B‖² del código = forma cerrada, para varios ρ.
2. ∇‖B‖² analítico = diferencias finitas (error relativo < 1e-4).
3. Una partícula soltada cerca converge a ρ = 0; el máximo de |F_ρ| está en ρ ≈ 0.342 h.
4. En campo uniforme horizontal: dos partículas cabeza-cola se atraen y lado a lado se repelen.
5. Σ fuerzas internas = 0.
6. Convergencia temporal: con Δt/2 la trayectoria cambia menos que una tolerancia.
7. Ninguna partícula atraviesa paredes en 10⁴ pasos con acciones aleatorias.

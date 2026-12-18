import torch
import torch.fft

def discretize_transducer(
    num_elements: int,
    pitch: float,
    element_width: float,
    element_height: float,
    f_max: float,
    c: float = 1540.0,
    elevation_focus_radius: float = float('inf'),
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Subdivide el transductor usando exclusivamente PyTorch.
    """
    # 1. Criterio de muestreo espacial (Nyquist espacial)
    lambda_min = c / f_max
    dx_target = lambda_min / 4.0
    dy_target = lambda_min / 4.0

    # 2. Número de sub-elementos usando torch.ceil (100% PyTorch)
    N_x = int(torch.ceil(torch.tensor(element_width / dx_target)).item())
    N_y = int(torch.ceil(torch.tensor(element_height / dy_target)).item())

    dx = element_width / N_x
    dy = element_height / N_y
    dS = dx * dy  # Área del sub-elemento (\Delta S)

    # 3. Centros de los elementos macroscópicos en X (azimut)
    x_centers = (torch.arange(num_elements, device=device, dtype=torch.float32) - (num_elements - 1) / 2.0) * pitch

    # 4. Grilla local de sub-elementos
    x_local = (torch.arange(N_x, device=device, dtype=torch.float32) - (N_x - 1) / 2.0) * dx
    y_local = (torch.arange(N_y, device=device, dtype=torch.float32) - (N_y - 1) / 2.0) * dy

    grid_x_local, grid_y_local = torch.meshgrid(x_local, y_local, indexing='ij')
    grid_x_local = grid_x_local.reshape(-1)
    grid_y_local = grid_y_local.reshape(-1)

    # 5. Coordenadas globales de los M_sub sub-elementos: [M_sub, 3]
    x_sub = (x_centers.unsqueeze(1) + grid_x_local.unsqueeze(0)).reshape(-1)
    y_sub = grid_y_local.repeat(num_elements)
    z_sub = torch.zeros_like(x_sub)

    sub_coords = torch.stack([x_sub, y_sub, z_sub], dim=1) # r'_m = (x'_m, y'_m, 0)

    # 6. Mapeo: índice de sub-elemento m -> índice de elemento macro n(m)
    element_idx = torch.arange(num_elements, device=device).repeat_interleave(N_x * N_y)

    # 7. Término geométrico de curvatura de la lente en elevación
    if elevation_focus_radius < float('inf'):
        lens_phase_term = (y_sub ** 2) / (2.0 * elevation_focus_radius)
    else:
        lens_phase_term = torch.zeros_like(y_sub)

    return {
        'sub_coords': sub_coords,
        'element_idx': element_idx,
        'dS': dS,
        'lens_phase_term': lens_phase_term,
        'M_sub': sub_coords.shape[0]
    }

def calculate_pfield(
    discretization: dict,
    field_points: torch.Tensor,  # [P, 3] Puntos r = (x, y, z)
    freqs: torch.Tensor,  # [F] Vector de frecuencias w = 2*pi*f
    apodization: torch.Tensor,  # [Num_elements] Apodización a_n
    delays: torch.Tensor,  # [Num_elements] Retardos tau_n
    excitation_spectrum: torch.Tensor,  # [F] O(w)*H_T(w)
    c: float = 1540.0,
    rho: float = 1000.0,
    attenuation_db_cm_mhz: float = 0.5,
    baffle_type: str = "soft",  # 'soft' (PFIELD default) o 'rigid'
    chunk_size: int = 1000,  # Lote de puntos de campo para VRAM
    eps: float = 1e-4,  # Threshold de seguridad (0.1 mm)
) -> torch.Tensor:
    """Calcula el campo de presión espectral P(r, w) con la corrección de fase

    exacta para la lente de elevación.
    """
    device = field_points.device
    sub_coords = discretization["sub_coords"]  # [M_sub, 3]
    element_idx = discretization["element_idx"]  # [M_sub]
    lens_phase_term = discretization["lens_phase_term"]  # [M_sub]
    dS = discretization["dS"]

    num_points = field_points.shape[0]
    num_freqs = freqs.shape[0]

    # 1. PARÁMETROS ACÚSTICOS
    omega = 2.0 * torch.pi * freqs  # [F]
    alpha_np_m = (attenuation_db_cm_mhz * 100.0 / 8.686) * (freqs / 1e6)  # [F]
    k_real = omega / c  # [F]

    const_factor = -1j * (rho * omega * dS) / (2.0 * torch.pi)  # [F]

    # 2. SOURCE TERM (Retardos electrónicos y apodización por canal)
    sub_apod = apodization[element_idx]  # [M_sub]
    sub_delay = delays[element_idx]  # [M_sub]

    # Convención de la ecuación de referencia: exp(+i * omega * Delta_tau_n)
    channel_delay_term = torch.exp(
        1j * omega.unsqueeze(0) * sub_delay.unsqueeze(1)
    )
    source_term = sub_apod.unsqueeze(1) * channel_delay_term  # [M_sub, F]

    P_field = torch.zeros(
        (num_points, num_freqs), dtype=torch.complex64, device=device
    )

    # 3. BUCLE SOBRE PUNTOS DE CAMPO
    for start_idx in range(0, num_points, chunk_size):
        end_idx = min(start_idx + chunk_size, num_points)
        pts_chunk = field_points[start_idx:end_idx]  # [P_chunk, 3]

        # 3.1 Distancia euclídea exacta en 3D
        diff = pts_chunk.unsqueeze(1) - sub_coords.unsqueeze(
            0
        )  # [P_chunk, M_sub, 3]
        d_m = torch.norm(diff, dim=2)  # [P_chunk, M_sub]

        d_m_safe = torch.clamp(d_m, min=eps)

        # 3.2 Factor de Oblicuidad
        if baffle_type == "soft":
            obliquity = pts_chunk[:, 2].unsqueeze(1) / d_m_safe
        else:
            obliquity = torch.ones_like(d_m_safe)

        # 3.3 PROPAGADOR FÍSICO CORREGIDO
        # Convención de la ecuación de referencia:
        # exp(+i*k*d_m) * exp(-i*k*y'^2/(2*Rf)).
        # total_phase = k*d_m - k*y'^2/(2*Rf), por lo que usamos exp(+i*total_phase).
        total_phase = k_real.unsqueeze(0).unsqueeze(
            0
        ) * d_m_safe.unsqueeze(2) - k_real.unsqueeze(0).unsqueeze(
            0
        ) * lens_phase_term.unsqueeze(
            0
        ).unsqueeze(
            2
        )

        phase_term = torch.exp(1j * total_phase)
        atten_term = torch.exp(
            -alpha_np_m.unsqueeze(0).unsqueeze(0) * d_m_safe.unsqueeze(2)
        )
        amplitude_term = (obliquity / d_m_safe).unsqueeze(2)

        propagator = amplitude_term * phase_term * atten_term

        # 3.4 Sumatoria espectral
        summation = torch.sum(propagator * source_term.unsqueeze(0), dim=1)

        total_spectral_excitation = (
            const_factor * excitation_spectrum
        ).unsqueeze(0)
        P_field[start_idx:end_idx, :] = summation * total_spectral_excitation

    return P_field

def calculate_rf_signals(P_tx: torch.Tensor, P_rx: torch.Tensor, scatterer_amplitudes: torch.Tensor, num_time_samples: int) -> torch.Tensor:
    """
    Toma los campos de presión espectral, calcula el eco y aplica la IFFT
    para obtener la señal en el dominio del tiempo.
    """
    # 1. Pulso-Eco: Multiplicación de Tx, Rx y reflectividad del tejido
    echo_spectrum = P_tx * scatterer_amplitudes.unsqueeze(1) * P_rx

    # 2. Suma de las contribuciones de todos los dispersores (scatterers)
    total_echo_spectrum = torch.sum(echo_spectrum, dim=0)

    # 3. Transformada Inversa Real (IFFT) para pasar al dominio del tiempo
    rf_signal = torch.fft.irfft(total_echo_spectrum, n=num_time_samples)

    return rf_signal


def generate_bmode(rf_matrix: torch.Tensor, dynamic_range: float = 60.0) -> torch.Tensor:
    """
    Extrae la envolvente de la matriz RF y aplica la compresión logarítmica (Punto 8).
    rf_matrix: Tensor de forma [muestras_tiempo, numero_de_lineas]
    """
    N = rf_matrix.shape[0]
    device = rf_matrix.device

    # 1. Transformada de Hilbert nativa en PyTorch (Señal analítica)
    rf_fft = torch.fft.fft(rf_matrix, dim=0)

    h = torch.zeros(N, device=device)
    if N % 2 == 0:
        h[0], h[N//2] = 1, 1
        h[1:N//2] = 2
    else:
        h[0] = 1
        h[1:(N+1)//2] = 2

    analytic_signal = torch.fft.ifft(rf_fft * h.unsqueeze(1), dim=0)

    # 2. Extracción de la envolvente (magnitud)
    envelope = torch.abs(analytic_signal)

    # 3. Normalización respecto al máximo global
    envelope_norm = envelope / torch.max(envelope)

    # 4. Compresión Logarítmica a decibelios
    b_mode = 20 * torch.log10(envelope_norm + 1e-12)

    # 5. Aplicar el límite de rango dinámico (ej. limitando a -60 dB)
    b_mode = torch.clamp(b_mode, min=-dynamic_range, max=0.0)

    return b_mode

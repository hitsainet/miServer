import { io, Socket } from 'socket.io-client';
import { useServerStore } from '@/stores/serverStore';
import { useUIStore } from '@/stores/uiStore';
import { useApprovalsStore } from '@/stores/approvalsStore';
import type {
  ActivationEvent,
  SystemMetricsEvent,
} from '@/types';

type EventCallback<T> = (data: T) => void;

interface SocketEventHandlers {
  // Model events (backend uses camelCase keys)
  'model:download:progress': EventCallback<{ modelId: number; progress: number }>;
  'model:download:complete': EventCallback<{ modelId: number }>;
  'model:download:error': EventCallback<{ modelId: number; error: unknown }>;
  'model:load:progress': EventCallback<{ modelId: number; stage: string; progress: number }>;
  'model:load:complete': EventCallback<{ modelId: number; memoryUsedMb: number }>;
  'model:load:error': EventCallback<{ modelId: number; error: unknown }>;
  'model:unload:complete': EventCallback<{ modelId: number }>;

  // SAE events (backend uses camelCase keys)
  'sae:download:progress': EventCallback<{ saeId: string; percent: number }>;
  'sae:download:complete': EventCallback<{ saeId: string }>;
  'sae:download:error': EventCallback<{ saeId: string; error: string }>;
  'sae:attached': EventCallback<{ saeId: string; layer: number; memoryMb: number }>;
  'sae:detached': EventCallback<{ saeId: string }>;

  // Steering events
  'steering:update': EventCallback<{ enabled: boolean; values: Record<string, number>; activeCount?: number }>;

  // Monitoring events
  'monitoring:activation': EventCallback<ActivationEvent>;

  // Sensing events (Feature 11) — payload excludes context (fetched via REST)
  'sensing:event': EventCallback<import('@/types/sensing').SensingEvent>;

  // Circuit edge sensing (Feature 15) — payload omits prompt text entirely
  'circuit:sensing:event': EventCallback<
    import('@/types/circuitSensing').CircuitSensingEvent
  >;

  // Probe monitors (Feature 24; Feature 39: ONE message per request, every result in it) —
  // each result omits every context_* key, i.e. no prompt text
  'probe:results': EventCallback<import('@/types/probe').ProbeResultsMessage>;
  /** Feature 36: ids, counts and a timestamp — never text. */
  'probe:session': EventCallback<{ session_id: string; turn_index: number; request_id: string; n_turns: number; has_transcript: boolean; at: number }>;

  // System events
  'system:metrics': EventCallback<SystemMetricsEvent>;

  // ENH-016 046: a lens mounted, unmounted, went stale or its file changed — ids and two booleans, never text.
  // Broadcast to every client (no room): the J-Lens page refetches its list.
  'jlens:changed': EventCallback<import('@/types/jlens').JLensChangedEvent>;

  // ENH-008: the approval queue — ids and status only, never the request's facts.
  'approval:created': EventCallback<{ id: string; action: string }>;
  'approval:resolved': EventCallback<{ id: string; status: string }>;
}

class SocketClient {
  private socket: Socket | null = null;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 5;
  private reconnectDelay = 1000;
  private disconnectTimeout: ReturnType<typeof setTimeout> | null = null;
  /**
   * Every subscription made through `on`, kept so it survives the socket being created later.
   *
   * ⚠ React runs a child's effects BEFORE its parent's, so a hook on the first page subscribed
   * while `App`'s connect effect had not run yet: `this.socket` was null, `on` did nothing, and the
   * page never heard an event until it was remounted. Subscriptions are now recorded and attached
   * when the socket is made (ENH-008, found while wiring the approval events).
   */
  private subscriptions = new Map<string, Set<(...args: never[]) => void>>();

  connect(url: string = ''): void {
    // Cancel any pending disconnect (handles React StrictMode double-invoke)
    if (this.disconnectTimeout) {
      clearTimeout(this.disconnectTimeout);
      this.disconnectTimeout = null;
    }

    // If already connected or connecting, don't create new socket
    if (this.socket?.connected || this.socket?.active) {
      return;
    }

    const serverStore = useServerStore.getState();
    serverStore.setConnectionStatus('connecting');

    this.socket = io(url, {
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: this.maxReconnectAttempts,
      reconnectionDelay: this.reconnectDelay,
    });

    this.setupEventHandlers();
    this.setupConnectionHandlers();
    for (const [event, handlers] of this.subscriptions) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      for (const handler of handlers) this.socket.on(event, handler as any);
    }
  }

  private setupConnectionHandlers(): void {
    if (!this.socket) return;

    const serverStore = useServerStore.getState();
    const uiStore = useUIStore.getState();

    this.socket.on('connect', () => {
      serverStore.setConnectionStatus('connected');
      this.reconnectAttempts = 0;
      this.joinRooms();
    });

    this.socket.on('disconnect', (reason) => {
      serverStore.setConnectionStatus('disconnected');
      if (reason === 'io server disconnect') {
        // Server disconnected, try to reconnect
        this.socket?.connect();
      }
    });

    this.socket.on('connect_error', () => {
      this.reconnectAttempts++;
      if (this.reconnectAttempts >= this.maxReconnectAttempts) {
        serverStore.setConnectionStatus('error');
        uiStore.addToast({
          type: 'error',
          message: 'Failed to connect to server',
        });
      }
    });
  }

  private setupEventHandlers(): void {
    if (!this.socket) return;

    const serverStore = useServerStore.getState();
    const uiStore = useUIStore.getState();

    // Helper to extract error message from backend error payloads
    // Backend sends error as { code, message, details } object or plain string
    const getErrorMessage = (error: unknown): string => {
      if (typeof error === 'string') return error;
      if (error && typeof error === 'object' && 'message' in error) {
        return (error as { message: string }).message;
      }
      return 'Unknown error';
    };

    // Model download events
    // Backend sends: { modelId, progress, downloadedBytes, totalBytes, speedBps? }
    this.socket.on('model:download:progress', (data: { modelId: number; progress: number }) => {
      if (data.modelId) {
        serverStore.setDownloadProgress(data.modelId, data.progress);
      }
    });

    // Backend sends: { modelId, localPath }
    this.socket.on('model:download:complete', (data: { modelId: number }) => {
      serverStore.updateModel(data.modelId, { status: 'ready' });
      serverStore.clearDownloadProgress(data.modelId);
      uiStore.addToast({
        type: 'success',
        message: 'Model downloaded successfully',
      });
    });

    // Backend sends: { modelId, error: { code, message, details } }
    this.socket.on(
      'model:download:error',
      (data: { modelId: number; error: unknown }) => {
        serverStore.clearDownloadProgress(data.modelId);
        serverStore.updateModel(data.modelId, { status: 'error' });
        uiStore.addToast({
          type: 'error',
          message: `Download failed: ${getErrorMessage(data.error)}`,
        });
      }
    );

    // Model load events
    // Backend sends: { modelId, stage, progress }
    this.socket.on(
      'model:load:progress',
      // eslint-disable-next-line @typescript-eslint/no-unused-vars
      (_data: { modelId: number; stage: string; progress: number }) => {
        serverStore.setModelLoading(true);
      }
    );

    // Backend sends: { modelId, memoryUsedMb }
    this.socket.on('model:load:complete', (data: { modelId: number; memoryUsedMb: number }) => {
      serverStore.updateModel(data.modelId, { status: 'loaded' });
      serverStore.setModelLoading(false);
      uiStore.addToast({
        type: 'success',
        message: 'Model loaded successfully',
      });
    });

    // Backend sends: { modelId, error: { code, message } }
    this.socket.on(
      'model:load:error',
      (data: { modelId: number; error: unknown }) => {
        serverStore.setModelLoading(false);
        serverStore.updateModel(data.modelId, { status: 'error' });
        uiStore.addToast({
          type: 'error',
          message: `Failed to load model: ${getErrorMessage(data.error)}`,
        });
      }
    );

    // Backend sends: { modelId }
    this.socket.on('model:unload:complete', (data: { modelId: number }) => {
      serverStore.setLoadedModel(null);
      serverStore.updateModel(data.modelId, { status: 'ready' });
      uiStore.addToast({
        type: 'info',
        message: 'Model unloaded',
      });
    });

    // SAE events
    // Backend sends: { saeId, percent }
    this.socket.on('sae:download:progress', (data: { saeId: string; percent: number }) => {
      if (data.saeId) {
        serverStore.setSAEDownloadProgress(data.saeId, data.percent);
      }
    });

    // Backend sends: { saeId }
    this.socket.on('sae:download:complete', (data: { saeId: string }) => {
      serverStore.updateSAE(data.saeId, { status: 'cached' });
      serverStore.clearSAEDownloadProgress(data.saeId);
      uiStore.addToast({
        type: 'success',
        message: 'SAE downloaded successfully',
      });
    });

    // Backend sends: { saeId, error } (error is a plain string)
    this.socket.on(
      'sae:download:error',
      (data: { saeId: string; error: string }) => {
        serverStore.clearSAEDownloadProgress(data.saeId);
        serverStore.updateSAE(data.saeId, { status: 'error' });
        uiStore.addToast({
          type: 'error',
          message: `SAE download failed: ${data.error}`,
        });
      }
    );

    // Backend emits 'sae:attached' with { saeId, layer, memoryMb } from the attach route (RR-9,
    // 2026-11-21: nothing emitted it before). State only: the tab that attached toasts from its
    // own request, and a toast here as well showed it twice.
    this.socket.on('sae:attached', (data: { saeId: string; layer: number; memoryMb: number }) => {
      serverStore.updateSAE(data.saeId, { status: 'attached' });
    });

    // Backend emits 'sae:detached' with { saeId } from the detach route and for each SAE an
    // unload detaches. Only THAT SAE: with several attached, clearing whichever the store shows
    // would report another SAE detached. State only, as above.
    this.socket.on('sae:detached', (data: { saeId: string }) => {
      serverStore.updateSAE(data.saeId, { status: 'cached' });
      const attachedSAE = useServerStore.getState().attachedSAE;
      if (attachedSAE && attachedSAE.id === data.saeId) {
        serverStore.setAttachedSAE(null);
      }
    });

    // Steering events
    // Backend sends { enabled, values: {idx: strength}, activeCount }
    // Frontend expects { enabled, sae_id, features: [{index, strength}] }
    this.socket.on('steering:update', (data: { enabled: boolean; values: Record<string, number>; activeCount?: number }) => {
      const features = Object.entries(data.values || {}).map(([index, strength]) => ({
        index: parseInt(index, 10),
        strength,
      }));
      serverStore.setSteering({
        enabled: data.enabled,
        sae_id: null,
        features,
      });
    });

    // Monitoring events
    // The backend emits the top-K activations for each forward pass.
    // We use two store paths:
    //   1. setLatestActivations  → populates the "Latest Activations" live panel
    //   2. addActivationRecord   → kept for backward compat (REST polling owns history)
    this.socket.on('monitoring:activation', (data: ActivationEvent) => {
      const uiState = useUIStore.getState();
      if (!uiState.monitoringPaused) {
        // Update the real-time "Latest Activations" panel
        serverStore.setLatestActivations(data.activations);

        // Also push into the history ring buffer for immediate feedback
        // (the REST poll will reconcile within 5 s; duplicates are harmless
        //  because history items are keyed by timestamp in the display)
        serverStore.addActivationRecord({
          timestamp: data.timestamp,
          request_id: data.request_id ?? '',
          token_position: data.position,
          activations: data.activations,
          top_k: data.activations, // socket already delivers top-K only
        });
      }
    });

    // ENH-008: the approval queue changed — the store reloads at once (the 15-second poll is the
    // backstop for a dropped event).
    this.socket.on('approval:created', () => {
      void useApprovalsStore.getState().refresh();
    });
    this.socket.on('approval:resolved', () => {
      void useApprovalsStore.getState().refresh();
    });

    // System events
    this.socket.on('system:metrics', (data: SystemMetricsEvent) => {
      serverStore.setSystemMetrics({
        gpuMemoryUsed: data.gpu_memory_used_mb,
        gpuMemoryTotal: data.gpu_memory_total_mb,
        gpuUtilization: data.gpu_utilization,
        gpuTemperature: data.gpu_temperature,
        // Each card. An older backend sends no list; an empty one then says
        // "no per-card data" rather than keeping a stale card on screen.
        gpus: data.gpus ?? [],
      });
    });
  }

  private joinRooms(): void {
    if (!this.socket?.connected) return;

    // Join monitoring room if enabled
    const serverStore = useServerStore.getState();
    if (serverStore.monitoring.enabled) {
      this.socket.emit('monitoring:join');
    }

    // Join system metrics room
    this.socket.emit('system:join');
  }

  disconnect(): void {
    // Use delayed disconnect to handle React StrictMode double-invoke
    // If connect() is called within 100ms, the disconnect is cancelled
    if (this.disconnectTimeout) {
      clearTimeout(this.disconnectTimeout);
    }

    this.disconnectTimeout = setTimeout(() => {
      if (this.socket) {
        this.socket.disconnect();
        this.socket = null;
      }
      useServerStore.getState().setConnectionStatus('disconnected');
      this.disconnectTimeout = null;
    }, 100);
  }

  disconnectImmediate(): void {
    // For cases where immediate disconnect is needed
    if (this.disconnectTimeout) {
      clearTimeout(this.disconnectTimeout);
      this.disconnectTimeout = null;
    }
    if (this.socket) {
      this.socket.disconnect();
      this.socket = null;
    }
    useServerStore.getState().setConnectionStatus('disconnected');
  }

  reconnect(): void {
    this.disconnectImmediate();
    this.connect();
  }

  emit<T>(event: string, data?: T): void {
    this.socket?.emit(event, data);
  }

  on<K extends keyof SocketEventHandlers>(
    event: K,
    handler: SocketEventHandlers[K]
  ): void {
    let handlers = this.subscriptions.get(event);
    if (!handlers) {
      handlers = new Set();
      this.subscriptions.set(event, handlers);
    }
    handlers.add(handler as (...args: never[]) => void);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.socket?.on(event, handler as any);
  }

  off<K extends keyof SocketEventHandlers>(
    event: K,
    handler?: SocketEventHandlers[K]
  ): void {
    // With a handler, remove only that listener — off(event) wholesale
    // silently killed sibling components' subscriptions (011 R1).
    if (handler) this.subscriptions.get(event)?.delete(handler as (...args: never[]) => void);
    else this.subscriptions.delete(event);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    this.socket?.off(event, handler as any);
  }

  get isConnected(): boolean {
    return this.socket?.connected ?? false;
  }
}

export const socketClient = new SocketClient();
export default socketClient;

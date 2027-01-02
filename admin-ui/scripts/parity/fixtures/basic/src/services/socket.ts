import { io } from 'socket.io-client';

class SocketClient {
  socket = io('/', { autoConnect: false });

  join(): void {
    this.socket.emit('system:join');
  }

  emit(event: string, data?: unknown): void {
    this.socket.emit(event, data);
  }
}

export const socketClient = new SocketClient();

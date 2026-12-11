import { Mounted } from './components/Mounted';
import { thingsApi } from './services/api';
import { socketClient } from './services/socket';

export default function App() {
  socketClient.join();
  return <Mounted onArchive={(id: string) => thingsApi.archive(id)} />;
}

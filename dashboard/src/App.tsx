import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Overview from './pages/Overview';
import Memories from './pages/Memories';
import SearchLab from './pages/SearchLab';
import KnowledgeGraph from './pages/KnowledgeGraph';
import Entities from './pages/Entities';
import Profiles from './pages/Profiles';
import Learning from './pages/Learning';
import Trust from './pages/Trust';
import Compliance from './pages/Compliance';
import Lifecycle from './pages/Lifecycle';
import MathHealth from './pages/MathHealth';
import Events from './pages/Events';
import Settings from './pages/Settings';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="memories" element={<Memories />} />
          <Route path="search" element={<SearchLab />} />
          <Route path="graph" element={<KnowledgeGraph />} />
          <Route path="entities" element={<Entities />} />
          <Route path="profiles" element={<Profiles />} />
          <Route path="learning" element={<Learning />} />
          <Route path="trust" element={<Trust />} />
          <Route path="compliance" element={<Compliance />} />
          <Route path="lifecycle" element={<Lifecycle />} />
          <Route path="math" element={<MathHealth />} />
          <Route path="events" element={<Events />} />
          <Route path="settings" element={<Settings />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

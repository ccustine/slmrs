import { useEffect, useState } from 'react';
import { getHealth, getStats, getEvents } from '../lib/api';
import { wsClient } from '../lib/ws';

function StatCard({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
  return (
    <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
      <p className="text-sm text-slate-400">{label}</p>
      <p className="text-2xl font-bold text-white mt-1">{value}</p>
      {sub && <p className="text-xs text-slate-500 mt-1">{sub}</p>}
    </div>
  );
}

export default function Overview() {
  const [health, setHealth] = useState<any>(null);
  const [stats, setStats] = useState<any>(null);
  const [events, setEvents] = useState<any[]>([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    getHealth().then(setHealth).catch(console.error);
    getStats().then(setStats).catch(console.error);
    getEvents(10).then((d) => setEvents(d.events || [])).catch(console.error);

    wsClient.connect();
    const unsub1 = wsClient.on('_connected', () => setConnected(true));
    const unsub2 = wsClient.on('_disconnected', () => setConnected(false));
    const unsub3 = wsClient.on('*', () => {
      // Refresh stats on any event
      getStats().then(setStats).catch(console.error);
      getEvents(10).then((d) => setEvents(d.events || [])).catch(console.error);
    });

    return () => { unsub1(); unsub2(); unsub3(); };
  }, []);

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-xl font-semibold text-white">Dashboard Overview</h2>
        <div className="flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${connected ? 'bg-green-500' : 'bg-red-500'}`} />
          <span className="text-xs text-slate-400">
            {connected ? 'Live' : 'Disconnected'}
          </span>
        </div>
      </div>

      {/* Stats grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        <StatCard label="Memories" value={stats?.fact_count ?? '-'} />
        <StatCard label="Entities" value={stats?.entity_count ?? '-'} />
        <StatCard label="Graph Edges" value={stats?.edge_count ?? '-'} />
        <StatCard
          label="DB Size"
          value={stats?.db_size_mb ? `${stats.db_size_mb} MB` : '-'}
        />
        <StatCard label="Mode" value={health?.mode ?? '-'} />
        <StatCard label="Profile" value={health?.profile ?? '-'} />
        <StatCard
          label="Status"
          value={health?.status === 'ok' ? 'Healthy' : 'Error'}
        />
        <StatCard label="WebSocket" value={connected ? 'Connected' : 'Off'} />
      </div>

      {/* Recent events */}
      <div className="bg-slate-800 rounded-lg border border-slate-700">
        <div className="px-4 py-3 border-b border-slate-700">
          <h3 className="text-sm font-medium text-white">Recent Events</h3>
        </div>
        <div className="divide-y divide-slate-700">
          {events.length === 0 ? (
            <p className="px-4 py-3 text-sm text-slate-500">No events yet</p>
          ) : (
            events.map((ev: any, i: number) => (
              <div key={i} className="px-4 py-2 flex items-center gap-3">
                <span className="text-xs font-mono text-blue-400">{ev.event_type}</span>
                <span className="text-xs text-slate-500 flex-1 truncate">
                  {typeof ev.payload === 'string' ? ev.payload : JSON.stringify(ev.payload)}
                </span>
                <span className="text-xs text-slate-600">{ev.timestamp?.slice(11, 19)}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

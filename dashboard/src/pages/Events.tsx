import { useEffect, useState, useRef } from 'react';
import { getEvents } from '../lib/api';
import { wsClient } from '../lib/ws';
import { Radio } from 'lucide-react';

const EVENT_COLORS: Record<string, string> = {
  remember: 'text-green-400 bg-green-400/10',
  recall: 'text-blue-400 bg-blue-400/10',
  observe: 'text-purple-400 bg-purple-400/10',
  search: 'text-cyan-400 bg-cyan-400/10',
  delete: 'text-red-400 bg-red-400/10',
  update: 'text-amber-400 bg-amber-400/10',
  compact: 'text-slate-400 bg-slate-400/10',
  mode_change: 'text-pink-400 bg-pink-400/10',
  profile_switch: 'text-indigo-400 bg-indigo-400/10',
};

export default function Events() {
  const [events, setEvents] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [connected, setConnected] = useState(false);
  const [typeFilter, setTypeFilter] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const feedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setLoading(true);
    getEvents(50)
      .then((d) => setEvents(d.events || []))
      .catch(console.error)
      .finally(() => setLoading(false));

    wsClient.connect();
    const unsub1 = wsClient.on('_connected', () => setConnected(true));
    const unsub2 = wsClient.on('_disconnected', () => setConnected(false));
    const unsub3 = wsClient.on('*', (data: any) => {
      if (data.event_type || data.type) {
        setEvents((prev) => [...prev, data].slice(-200));
      }
    });

    return () => { unsub1(); unsub2(); unsub3(); };
  }, []);

  useEffect(() => {
    if (autoScroll && feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [events, autoScroll]);

  const eventTypes = [...new Set(events.map((e) => e.event_type || e.type).filter(Boolean))];

  const filtered = typeFilter
    ? events.filter((e) => (e.event_type || e.type) === typeFilter)
    : events;

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <Radio size={20} className="text-slate-400" />
          <h2 className="text-xl font-semibold text-white">Events</h2>
          <div className="flex items-center gap-2 ml-3">
            <span className={`w-2 h-2 rounded-full ${connected ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`} />
            <span className="text-xs text-slate-400">
              {connected ? 'Live' : 'Disconnected'}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <label className="flex items-center gap-1.5 text-xs text-slate-400">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
              className="rounded bg-slate-700 border-slate-600"
            />
            Auto-scroll
          </label>
          <select
            className="bg-slate-800 border border-slate-700 rounded px-3 py-1.5 text-sm text-slate-300"
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
          >
            <option value="">All types</option>
            {eventTypes.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </div>
      </div>

      {loading ? (
        <p className="text-sm text-slate-400">Loading...</p>
      ) : (
        <div
          ref={feedRef}
          className="bg-slate-800 rounded-lg border border-slate-700 divide-y divide-slate-700 max-h-[600px] overflow-y-auto"
        >
          {filtered.length === 0 ? (
            <p className="px-4 py-6 text-sm text-slate-500 text-center">No events</p>
          ) : (
            filtered.map((ev: any, i: number) => {
              const eventType = ev.event_type || ev.type || 'unknown';
              const colorClass = EVENT_COLORS[eventType] || 'text-slate-400 bg-slate-700';
              const payload = ev.payload || ev.data || {};

              return (
                <div key={i} className="px-4 py-2.5 flex items-start gap-3">
                  <span className="text-xs font-mono text-slate-600 w-16 shrink-0 mt-0.5">
                    {(ev.timestamp || '').slice(11, 19)}
                  </span>
                  <span className={`px-2 py-0.5 rounded text-xs shrink-0 ${colorClass}`}>
                    {eventType}
                  </span>
                  <span className="text-xs text-slate-400 flex-1 truncate">
                    {typeof payload === 'string' ? payload : JSON.stringify(payload)}
                  </span>
                </div>
              );
            })
          )}
        </div>
      )}

      <p className="text-xs text-slate-600 mt-2">
        Showing {filtered.length} events
        {typeFilter && ` (filtered by: ${typeFilter})`}
      </p>
    </div>
  );
}

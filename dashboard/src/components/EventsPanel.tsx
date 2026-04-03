import { useEffect, useState, useRef } from 'react';
import { wsClient } from '../lib/ws';
import { Radio } from 'lucide-react';

const MAX_EVENTS = 100;

const EVENT_COLORS: Record<string, string> = {
  'memory.stored': 'text-green-400',
  'memory.recalled': 'text-cyan-400',
  'memory.deleted': 'text-red-400',
  'memory.updated': 'text-amber-400',
  'search.executed': 'text-cyan-400',
  'system.mode_changed': 'text-pink-400',
  'system.profile_switched': 'text-indigo-400',
  'engine.graph_built': 'text-blue-400',
  'learning.feedback': 'text-purple-400',
  'learning.outcome': 'text-purple-400',
  'system.': 'text-blue-400',
  'engine.': 'text-blue-400',
  'learning.': 'text-purple-400',
  'error.': 'text-red-400',
  'trust.': 'text-purple-400',
};

function getEventColor(eventType: string): string {
  // Exact match first
  if (EVENT_COLORS[eventType]) return EVENT_COLORS[eventType];
  // Prefix match
  for (const [prefix, color] of Object.entries(EVENT_COLORS)) {
    if (prefix.endsWith('.') && eventType.startsWith(prefix)) return color;
  }
  return 'text-orange-400';
}

interface EventItem {
  event_id?: string;
  event_type: string;
  payload: any;
  source_agent?: string;
  timestamp: string;
}

export default function EventsPanel() {
  const [events, setEvents] = useState<EventItem[]>([]);
  const [connected, setConnected] = useState(false);
  const feedRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    wsClient.connect();
    const unsub1 = wsClient.on('_connected', () => setConnected(true));
    const unsub2 = wsClient.on('_disconnected', () => setConnected(false));
    const unsub3 = wsClient.on('*', (data: any) => {
      // The server wraps events as { type: "event", event: { event_type, ... } }
      // Also handle flat events with event_type directly
      let ev: EventItem | null = null;

      if (data.type === 'event' && data.event) {
        ev = data.event;
      } else if (data.event_type && data.event_type !== '_connected' && data.event_type !== '_disconnected') {
        ev = data;
      }

      if (ev && ev.event_type) {
        setEvents((prev) => [...prev, ev!].slice(-MAX_EVENTS));
      }
    });

    return () => { unsub1(); unsub2(); unsub3(); };
  }, []);

  useEffect(() => {
    if (feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [events]);

  return (
    <div className="border-t border-orange-500/60 bg-slate-900 flex flex-col" style={{ height: '160px' }}>
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-1 border-b border-orange-500/30 shrink-0">
        <div className="flex items-center gap-2">
          <Radio size={12} className="text-orange-400" />
          <span className="text-xs font-medium text-orange-400">Events</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className={`w-1.5 h-1.5 rounded-full ${connected ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`} />
          <span className="text-[10px] text-slate-500">
            {connected ? 'Live' : 'Disconnected'}
          </span>
          <span className="text-[10px] text-slate-600 ml-2">{events.length} events</span>
        </div>
      </div>

      {/* Event list */}
      <div ref={feedRef} className="flex-1 overflow-y-auto divide-y divide-slate-800/50">
        {events.length === 0 ? (
          <p className="px-3 py-2 text-xs text-slate-600 text-center">No events yet</p>
        ) : (
          events.map((ev, i) => {
            const colorClass = getEventColor(ev.event_type);
            const payloadStr = typeof ev.payload === 'string'
              ? ev.payload
              : JSON.stringify(ev.payload);
            const preview = payloadStr.length > 100
              ? payloadStr.slice(0, 97) + '...'
              : payloadStr;

            return (
              <div key={ev.event_id || i} className="px-3 py-1 flex items-center gap-2 hover:bg-slate-800/50">
                <span className="text-[10px] font-mono text-slate-600 w-14 shrink-0">
                  {(ev.timestamp || '').slice(11, 19)}
                </span>
                <span className={`text-[11px] font-mono w-36 shrink-0 truncate ${colorClass}`}>
                  {ev.event_type}
                </span>
                <span className="text-[10px] text-slate-500 flex-1 truncate">
                  {preview}
                </span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

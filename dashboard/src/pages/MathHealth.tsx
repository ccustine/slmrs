import { useEffect, useState } from 'react';
import { getHealth } from '../lib/api';
import { Activity } from 'lucide-react';

const STATUS_STYLES: Record<string, { badge: string; bg: string }> = {
  ok: { badge: 'text-green-400 bg-green-400/10', bg: 'border-green-500/30' },
  enabled: { badge: 'text-green-400 bg-green-400/10', bg: 'border-green-500/30' },
  disabled: { badge: 'text-amber-400 bg-amber-400/10', bg: 'border-amber-500/30' },
  error: { badge: 'text-red-400 bg-red-400/10', bg: 'border-red-500/30' },
  degraded: { badge: 'text-amber-400 bg-amber-400/10', bg: 'border-amber-500/30' },
};

function StatusCard({ name, component }: { name: string; component: any }) {
  if (!component) return null;

  const status = typeof component === 'string' ? component : (component.status || 'unknown');
  const style = STATUS_STYLES[status] || { badge: 'text-slate-400 bg-slate-700', bg: 'border-slate-700' };

  const details = typeof component === 'object' ? { ...component } : {};
  delete details.status;

  return (
    <div className={`bg-slate-800 rounded-lg border p-4 ${style.bg}`}>
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-sm font-medium text-white capitalize">{name.replace(/_/g, ' ')}</h4>
        <span className={`px-2 py-0.5 rounded text-xs ${style.badge}`}>
          {status}
        </span>
      </div>
      {Object.keys(details).length > 0 && (
        <div className="space-y-1">
          {Object.entries(details).map(([k, v]) => (
            <div key={k} className="flex justify-between">
              <span className="text-xs text-slate-500">{k.replace(/_/g, ' ')}</span>
              <span className="text-xs text-slate-300">
                {typeof v === 'object' ? JSON.stringify(v) : String(v)}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function MathHealth() {
  const [health, setHealth] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    getHealth()
      .then(setHealth)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">System Health</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  const components = health?.components || {};
  const componentNames = ['database', 'embedder', 'llm', 'fisher_rao', 'sheaf', 'langevin'];
  const overallStatus = health?.status || 'unknown';
  const overallStyle = STATUS_STYLES[overallStatus] || STATUS_STYLES.disabled;

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <Activity size={20} className="text-slate-400" />
          <h2 className="text-xl font-semibold text-white">System Health</h2>
        </div>
        <span className={`px-3 py-1 rounded text-sm ${overallStyle.badge}`}>
          {overallStatus.toUpperCase()}
        </span>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 mb-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {/* Summary info */}
      {health && (
        <div className="grid grid-cols-3 gap-3 mb-6">
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Mode</p>
            <p className="text-sm font-medium text-white mt-1">{health.mode || '-'}</p>
          </div>
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Profile</p>
            <p className="text-sm font-medium text-white mt-1">{health.profile || '-'}</p>
          </div>
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-3">
            <p className="text-xs text-slate-500">Version</p>
            <p className="text-sm font-medium text-white mt-1">{health.version || '-'}</p>
          </div>
        </div>
      )}

      {/* Component health cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {componentNames.map((name) => (
          <StatusCard
            key={name}
            name={name}
            component={components[name] || { status: 'unknown' }}
          />
        ))}
      </div>
    </div>
  );
}

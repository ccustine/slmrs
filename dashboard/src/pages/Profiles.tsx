import { useEffect, useState } from 'react';
import { getProfiles, createProfile, switchProfile, deleteProfile } from '../lib/api';
import { UserCircle, Trash2, Plus, Check } from 'lucide-react';

export default function Profiles() {
  const [profiles, setProfiles] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [showCreate, setShowCreate] = useState(false);
  const [newName, setNewName] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [error, setError] = useState('');

  const load = () => {
    setLoading(true);
    getProfiles()
      .then((d) => setProfiles(d.profiles || d || []))
      .catch(console.error)
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  const handleCreate = async () => {
    if (!newName.trim()) return;
    setError('');
    try {
      await createProfile(newName.trim(), newDesc.trim());
      setNewName('');
      setNewDesc('');
      setShowCreate(false);
      load();
    } catch (e: any) {
      setError(e.message || 'Failed to create profile');
    }
  };

  const handleSwitch = async (name: string) => {
    try {
      await switchProfile(name);
      load();
    } catch (e) {
      console.error(e);
    }
  };

  const handleDelete = async (name: string) => {
    if (!confirm(`Delete profile "${name}"?`)) return;
    try {
      await deleteProfile(name);
      load();
    } catch (e) {
      console.error(e);
    }
  };

  if (loading) {
    return (
      <div>
        <h2 className="text-xl font-semibold text-white mb-4">Profiles</h2>
        <p className="text-sm text-slate-400">Loading...</p>
      </div>
    );
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <UserCircle size={20} className="text-slate-400" />
          <h2 className="text-xl font-semibold text-white">Profiles</h2>
        </div>
        <button
          onClick={() => setShowCreate(!showCreate)}
          className="flex items-center gap-1 px-3 py-1.5 bg-blue-600 text-white text-sm rounded hover:bg-blue-700"
        >
          <Plus size={14} /> New Profile
        </button>
      </div>

      {/* Create form */}
      {showCreate && (
        <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 mb-4">
          <div className="flex flex-col gap-3">
            <input
              className="bg-slate-900 border border-slate-600 rounded px-3 py-2 text-sm text-white placeholder-slate-500"
              placeholder="Profile name"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
            />
            <input
              className="bg-slate-900 border border-slate-600 rounded px-3 py-2 text-sm text-white placeholder-slate-500"
              placeholder="Description (optional)"
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
            />
            {error && <p className="text-xs text-red-400">{error}</p>}
            <div className="flex gap-2">
              <button
                onClick={handleCreate}
                className="px-4 py-1.5 bg-blue-600 text-white text-sm rounded hover:bg-blue-700"
              >Create</button>
              <button
                onClick={() => setShowCreate(false)}
                className="px-4 py-1.5 bg-slate-700 text-white text-sm rounded hover:bg-slate-600"
              >Cancel</button>
            </div>
          </div>
        </div>
      )}

      {/* Profile list */}
      <div className="grid gap-3">
        {profiles.length === 0 ? (
          <div className="bg-slate-800 rounded-lg border border-slate-700 p-6">
            <p className="text-sm text-slate-500 text-center">No profiles found</p>
          </div>
        ) : (
          profiles.map((p: any, i: number) => (
            <div
              key={p.name || i}
              className={`bg-slate-800 rounded-lg border p-4 flex items-center gap-4 ${
                p.active ? 'border-blue-500' : 'border-slate-700'
              }`}
            >
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium text-white">{p.name}</span>
                  {p.active && (
                    <span className="px-2 py-0.5 rounded text-xs text-green-400 bg-green-400/10">
                      Active
                    </span>
                  )}
                </div>
                {p.description && (
                  <p className="text-xs text-slate-400 mt-1">{p.description}</p>
                )}
                <p className="text-xs text-slate-500 mt-1">
                  {p.memory_count ?? 0} memories
                </p>
              </div>
              <div className="flex gap-2">
                {!p.active && (
                  <button
                    onClick={() => handleSwitch(p.name)}
                    className="flex items-center gap-1 px-3 py-1.5 bg-slate-700 text-slate-300 text-xs rounded hover:bg-slate-600"
                  >
                    <Check size={12} /> Switch
                  </button>
                )}
                <button
                  onClick={() => handleDelete(p.name)}
                  className="p-1.5 text-slate-500 hover:text-red-400"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

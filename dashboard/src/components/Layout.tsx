import { NavLink, Outlet } from 'react-router-dom';
import {
  LayoutDashboard, Brain, Search, Network, Users, Settings,
  Activity, Shield, Scale, Gauge, Heart, Database
} from 'lucide-react';
import EventsPanel from './EventsPanel';

const tabs = [
  { path: '/', label: 'Overview', icon: LayoutDashboard },
  { path: '/memories', label: 'Memories', icon: Brain },
  { path: '/search', label: 'Search Lab', icon: Search },
  { path: '/graph', label: 'Knowledge Graph', icon: Network },
  { path: '/entities', label: 'Entities', icon: Users },
  { path: '/profiles', label: 'Profiles', icon: Database },
  { path: '/learning', label: 'Learning', icon: Activity },
  { path: '/trust', label: 'Trust', icon: Shield },
  { path: '/compliance', label: 'Compliance', icon: Scale },
  { path: '/lifecycle', label: 'Lifecycle', icon: Gauge },
  { path: '/math', label: 'Math Health', icon: Heart },
  { path: '/events', label: 'Events', icon: Activity },
  { path: '/settings', label: 'Settings', icon: Settings },
];

export default function Layout() {
  return (
    <div className="flex h-screen">
      {/* Sidebar */}
      <nav className="w-56 bg-slate-900 border-r border-slate-700 flex flex-col">
        <div className="p-4 border-b border-slate-700">
          <h1 className="text-lg font-bold text-white">slmrs</h1>
          <p className="text-xs text-slate-400">SuperLocalMemory</p>
        </div>
        <div className="flex-1 overflow-y-auto py-2">
          {tabs.map(({ path, label, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              end={path === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-4 py-2 text-sm transition-colors ${
                  isActive
                    ? 'bg-blue-600/20 text-blue-400 border-r-2 border-blue-400'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
                }`
              }
            >
              <Icon size={16} />
              {label}
            </NavLink>
          ))}
        </div>
        <div className="p-3 border-t border-slate-700 text-xs text-slate-500">
          Rust Edition
        </div>
      </nav>

      {/* Main content + events panel */}
      <div className="flex-1 flex flex-col min-w-0">
        <main className="flex-1 bg-slate-950 overflow-y-auto">
          <div className="p-6 max-w-7xl mx-auto">
            <Outlet />
          </div>
        </main>
        <EventsPanel />
      </div>
    </div>
  );
}

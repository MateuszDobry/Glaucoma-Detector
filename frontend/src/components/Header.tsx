import { Eye, LoaderCircle, Monitor, Moon, Sun, WifiOff, CircleCheck } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ApiStatus } from '@/hooks/useApiStatus'
import type { Theme } from '@/hooks/useTheme'

const THEME_ICON = { system: Monitor, light: Sun, dark: Moon }
const THEME_LABEL: Record<Theme, string> = { system: 'System theme', light: 'Light theme', dark: 'Dark theme' }

function StatusBadge({ status }: { status: ApiStatus }) {
  if (status === 'ready') {
    return (
      <Badge variant="secondary" className="gap-1.5">
        <CircleCheck className="text-emerald-600 dark:text-emerald-400" /> Server ready
      </Badge>
    )
  }
  if (status === 'offline') {
    return (
      <Badge variant="destructive" className="gap-1.5">
        <WifiOff /> Server unreachable
      </Badge>
    )
  }
  return (
    <Badge variant="outline" className="gap-1.5" title="The GPU server scales to zero when idle; the first start takes about 10-15 s.">
      <LoaderCircle className="animate-spin" /> Waking up server…
    </Badge>
  )
}

export function Header({ status, theme, onToggleTheme }: { status: ApiStatus; theme: Theme; onToggleTheme: () => void }) {
  const ThemeIcon = THEME_ICON[theme]
  return (
    <header className="border-b bg-background/80 backdrop-blur">
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <span className="flex size-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <Eye className="size-5" />
          </span>
          <div className="leading-tight">
            <h1 className="text-base font-semibold">Glaucoma AI</h1>
            <p className="text-xs text-muted-foreground">Fundus image analysis · research demo</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={status} />
          <Button variant="ghost" size="icon" onClick={onToggleTheme} aria-label={THEME_LABEL[theme]} title={THEME_LABEL[theme]}>
            <ThemeIcon />
          </Button>
        </div>
      </div>
    </header>
  )
}

import { useRef, useState, type DragEvent } from 'react'
import { ImageUp, ScanSearch, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { cn } from '@/lib/utils'

interface Props {
  file: File | null
  previewUrl: string | null
  onSelect: (file: File) => void
  onClear: () => void
  onAnalyze: () => void
}

function formatSize(bytes: number) {
  return bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`
}

export function UploadCard({ file, previewUrl, onSelect, onClear, onAnalyze }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  const handleDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    const dropped = event.dataTransfer.files?.[0]
    if (dropped) onSelect(dropped)
  }

  return (
    <Card>
      <CardContent className="flex flex-col gap-4">
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,.jpg,.jpeg,.png"
          className="hidden"
          data-testid="file-input"
          onChange={(event) => {
            const picked = event.target.files?.[0]
            if (picked) onSelect(picked)
            event.target.value = '' // allow picking the same file again
          }}
        />

        {file && previewUrl ? (
          <div className="flex flex-col items-center gap-4 sm:flex-row sm:items-start">
            <img
              src={previewUrl}
              alt="Selected fundus preview"
              className="h-52 w-52 shrink-0 rounded-lg bg-black object-contain ring-1 ring-foreground/10"
            />
            <div className="flex min-w-0 flex-1 flex-col gap-3 self-stretch">
              <div className="min-w-0">
                <p className="truncate font-medium" title={file.name}>
                  {file.name}
                </p>
                <p className="text-sm text-muted-foreground">{formatSize(file.size)}</p>
              </div>
              <div className="mt-auto flex flex-wrap gap-2">
                <Button size="lg" onClick={onAnalyze}>
                  <ScanSearch /> Analyze image
                </Button>
                <Button size="lg" variant="outline" onClick={() => inputRef.current?.click()}>
                  Choose another
                </Button>
                <Button size="lg" variant="ghost" onClick={onClear}>
                  <X /> Remove
                </Button>
              </div>
            </div>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            className={cn(
              'flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-14 text-center transition-colors outline-none',
              'hover:border-primary/50 hover:bg-muted/50 focus-visible:ring-3 focus-visible:ring-ring/50',
              dragging ? 'border-primary bg-muted' : 'border-border',
            )}
          >
            <span className="flex size-12 items-center justify-center rounded-full bg-muted">
              <ImageUp className="size-6 text-muted-foreground" />
            </span>
            <span className="text-base font-medium">Drop a fundus photo here, or click to browse</span>
            <span className="text-sm text-muted-foreground">JPG or PNG · up to 10 MB</span>
          </button>
        )}
      </CardContent>
    </Card>
  )
}

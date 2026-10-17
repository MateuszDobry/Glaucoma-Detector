import { RotateCcw, TriangleAlert } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'

interface Props {
  message: string
  canRetry: boolean
  onRetry: () => void
  onReset: () => void
}

export function ErrorView({ message, canRetry, onRetry, onReset }: Props) {
  return (
    <Alert variant="destructive" className="py-3">
      <TriangleAlert />
      <AlertTitle>Analysis could not be completed</AlertTitle>
      <AlertDescription>
        <p>{message}</p>
        <div className="mt-3 flex flex-wrap gap-2">
          {canRetry && (
            <Button size="sm" variant="outline" onClick={onRetry}>
              <RotateCcw /> Try again
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={onReset}>
            Choose another image
          </Button>
        </div>
      </AlertDescription>
    </Alert>
  )
}

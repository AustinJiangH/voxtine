import * as Select from "@radix-ui/react-select";
import * as Switch from "@radix-ui/react-switch";
import * as Tooltip from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";

const DEFAULT_SELECT_VALUE = "__voxtine_default__";

export type GlassSelectOption = {
  value: string;
  label: string;
};

export function GlassSelect({
  value,
  options,
  onChange,
  placeholder = "Default",
}: {
  value: string;
  options: GlassSelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
}) {
  return (
    <Select.Root
      value={value || DEFAULT_SELECT_VALUE}
      onValueChange={(next) =>
        onChange(next === DEFAULT_SELECT_VALUE ? "" : next)
      }
    >
      <Select.Trigger className="flex min-h-9 w-full items-center justify-between gap-2 rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] px-3 py-2 text-left text-[13px] text-[var(--color-text-primary)] transition-[border-color,box-shadow] duration-150 focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] data-[placeholder]:text-[var(--color-text-tertiary)]">
        <Select.Value placeholder={placeholder} />
        <Select.Icon className="text-[11px] text-[var(--color-text-tertiary)]">
          ⌄
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          position="popper"
          sideOffset={6}
          className="glass-2 z-[200] max-h-[280px] min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-[8px] p-1 text-[13px] text-[var(--color-text-primary)]"
        >
          <Select.Viewport>
            <GlassSelectItem value={DEFAULT_SELECT_VALUE}>
              {placeholder}
            </GlassSelectItem>
            {options.map((option) => (
              <GlassSelectItem key={option.value} value={option.value}>
                {option.label}
              </GlassSelectItem>
            ))}
          </Select.Viewport>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}

function GlassSelectItem({
  value,
  children,
}: {
  value: string;
  children: ReactNode;
}) {
  return (
    <Select.Item
      value={value}
      className="relative flex cursor-default select-none items-center rounded-[6px] px-2 py-1.5 pr-7 text-[13px] outline-none data-[highlighted]:bg-[var(--color-accent-soft)] data-[highlighted]:text-[var(--color-accent)]"
    >
      <Select.ItemText>{children}</Select.ItemText>
      <Select.ItemIndicator className="absolute right-2 text-[var(--color-accent)]">
        ✓
      </Select.ItemIndicator>
    </Select.Item>
  );
}

export function GlassSwitch({
  checked,
  onCheckedChange,
  label,
}: {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label?: string;
}) {
  return (
    <label className="inline-flex items-center gap-3">
      <Switch.Root
        checked={checked}
        onCheckedChange={onCheckedChange}
        className="relative h-5 w-9 rounded-full bg-[var(--color-text-tertiary)] outline-none transition-colors duration-200 focus:ring-2 focus:ring-[var(--color-accent-soft)] data-[state=checked]:bg-[var(--color-accent)]"
      >
        <Switch.Thumb className="block h-4 w-4 translate-x-[2px] rounded-full bg-white shadow-[0_1px_2px_rgba(0,0,0,0.2)] transition-transform duration-200 data-[state=checked]:translate-x-[18px]" />
      </Switch.Root>
      {label && (
        <span className="text-[13px] text-[var(--color-text-secondary)]">
          {label}
        </span>
      )}
    </label>
  );
}

export function GlassTooltip({
  content,
  children,
}: {
  content: ReactNode;
  children: ReactNode;
}) {
  return (
    <Tooltip.Provider delayDuration={250}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            sideOffset={6}
            className="glass-2 z-[220] max-w-[360px] rounded-[8px] px-2.5 py-1.5 text-[12px] text-[var(--color-text-primary)]"
          >
            {content}
            <Tooltip.Arrow className="fill-[var(--color-surface-2)]" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

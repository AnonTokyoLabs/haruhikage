// Package adt provides lightweight generic Set, SyncMap, and map-Sweep primitives.
package adt

import "sync"

// Set is a generic hash set backed by a Go map.
type Set[T comparable] map[T]struct{}

func NewSet[T comparable](elems ...T) Set[T] {
	s := make(Set[T], len(elems))
	for _, v := range elems {
		s[v] = struct{}{}
	}
	return s
}

func NewSetWithCap[T comparable](n int) Set[T] {
	return make(Set[T], n)
}

func (s Set[T]) Add(v T) { s[v] = struct{}{} }

func (s Set[T]) AddNew(v T) bool {
	if _, ok := s[v]; ok {
		return false
	}
	s[v] = struct{}{}
	return true
}

func (s Set[T]) Delete(v T) { delete(s, v) }

func (s Set[T]) Has(v T) bool {
	if len(s) == 0 {
		return false
	}
	_, ok := s[v]
	return ok
}

func (s Set[T]) IsEmpty() bool { return len(s) == 0 }

func (s Set[T]) Clone() Set[T] {
	out := make(Set[T], len(s))
	for k := range s {
		out[k] = struct{}{}
	}
	return out
}

// SyncMap is a typed concurrent map backed by sync.Map.
type SyncMap[K comparable, V any] struct {
	m sync.Map
}

func (s *SyncMap[K, V]) Load(key K) (V, bool) {
	v, ok := s.m.Load(key)
	if !ok {
		var zero V
		return zero, false
	}
	return v.(V), true
}

func (s *SyncMap[K, V]) Store(key K, val V) {
	s.m.Store(key, val)
}

func (s *SyncMap[K, V]) LoadOrStore(key K, val V) (V, bool) {
	actual, loaded := s.m.LoadOrStore(key, val)
	return actual.(V), loaded
}

// Sweep removes every entry from m for which drop returns true, invoking free first.
func Sweep[K comparable, V any](m map[K]V, drop func(V) bool, free func(V)) {
	for k, v := range m {
		if drop(v) {
			free(v)
			delete(m, k)
		}
	}
}
